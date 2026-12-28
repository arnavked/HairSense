"""
HairSense FastAPI Backend Application.

Fulfills:
- BE-001: Photo upload endpoint with type/size validation (JPEG/PNG, <=10MB)
- BE-002: Orchestration pipeline: quality check -> landmarks -> classification -> response
- BE-003: Recommendation endpoint (face shape, texture, maintenance -> ranked results)
- BE-004: Explanation endpoint
- BE-005: Barber sheet endpoint
- BE-006: Rate limiting on endpoints
- BE-007: Privacy logging (no raw photos or landmark coordinates logged per SA-10)
- BE-008: Ephemeral in-memory photo processing (never persisted to disk per SA-1)
"""

from __future__ import annotations

import json
import logging
import os
import time
from functools import lru_cache
from io import BytesIO
from typing import Literal, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field, field_validator

from api import tryon
from api.rate_limit import (
    build_rate_limiter,
    build_rate_limiter_from_env,
    env_positive_int,
)
from barber.generator import BarberSheetGenerator
from explanation.engine import ExplanationInput, LLMPolishedExplanationEngine
from recommendation.engine import (
    RecommendationRanker,
    extract_recommendation_features,
    load_catalog,
)
from vision.face_features import extract_face_map, extract_face_shape_features
from vision.face_classifier import FaceShapeClassifier
from vision.face_landmarks import FaceLandmarkExtractor
from vision.quality import QualityChecker

# SA-10 Privacy-Safe Logging Configuration
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("hairsense.api")

APP_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "img-src 'self' data: blob:; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src https://fonts.gstatic.com; "
    # The two hashes allow the landing page's inline head lines (hero entrance and
    # moment guards from the design kit); update them if those lines change.
    "script-src 'self' 'sha256-tLacyvDXM7iOBdrKicHZHGDOpIjXw5dTwO25l/lTFaI=' "
    "'sha256-1bYHHe3SE5ji7T/2HhIPPaOd3hoICy83QpaTDL+iRYk='; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)

# Swagger UI and ReDoc load their bundles from jsDelivr and use inline scripts.
DOCS_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; "
    "img-src 'self' data: https://fastapi.tiangolo.com; "
    "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'"
)

app = FastAPI(
    title="HairSense API",
    version="1.0.0",
    description="AI-assisted hairstyle recommendation backend",
)

# CORS: explicit local-development origins only. The bundled frontend is served
# same-origin, so CORS is mainly useful when running a separate dev server.
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "HAIRSENSE_ALLOWED_ORIGINS",
        "http://localhost:8000,http://127.0.0.1:8000",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

FRONTEND_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend"
)
# Top-level frontend files the landing page links to; anything else under
# frontend/ is reached only through /static or /assets.
FRONTEND_PAGES = {"app.html", "privacy.html", "page.css", "favicon.svg"}

if os.path.exists(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
    app.mount(
        "/assets",
        StaticFiles(directory=os.path.join(FRONTEND_DIR, "assets")),
        name="assets",
    )

    @app.get("/")
    def serve_frontend():
        return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))

    @app.get("/app")
    def serve_app_flow():
        return FileResponse(os.path.join(FRONTEND_DIR, "app.html"))


# BE-006: Sliding-window rate limiter. In-memory by default; set
# HAIRSENSE_REDIS_URL to share limits across workers and replicas.
def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


TRUST_PROXY_HEADERS = _env_flag("HAIRSENSE_TRUST_PROXY")

# Render terminates TLS and sets RENDER=true, so enable the redirect by default
# there even if the blueprint environment was not synced.
FORCE_HTTPS = _env_flag("HAIRSENSE_FORCE_HTTPS", default=_env_flag("RENDER"))

rate_limiter = build_rate_limiter_from_env()

# Every preview costs money, so all visitors together share one rolling daily cap.
preview_limiter = build_rate_limiter(
    env_positive_int("HAIRSENSE_TRYON_DAILY_LIMIT", 50), 24 * 60 * 60
)


def _client_key(request: Request) -> str:
    """
    Identify the caller for rate limiting.

    Proxy headers are only honored when HAIRSENSE_TRUST_PROXY is explicitly
    enabled, because untrusted clients can spoof them. When enabled, prefer
    X-Real-IP (set by nginx to $remote_addr) and otherwise use the last
    X-Forwarded-For hop, which is the one appended by the trusted proxy. Using
    the first hop would let a client prepend a forged address.
    """
    if TRUST_PROXY_HEADERS:
        real_ip = request.headers.get("x-real-ip")
        if real_ip and real_ip.strip():
            return real_ip.strip()
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            hops = [hop.strip() for hop in forwarded.split(",") if hop.strip()]
            if hops:
                return hops[-1]
    return request.client.host if request.client else "unknown"


@app.middleware("http")
async def rate_limiting_and_privacy_logging_middleware(request: Request, call_next):
    # Static assets and the frontend do not consume the API quota.
    is_api_request = request.url.path.startswith("/api/")

    if is_api_request:
        decision = rate_limiter.check(_client_key(request))
        if not decision.allowed:
            # SA-10: do not log client IP addresses.
            logger.warning("Rate limit exceeded on %s", request.url.path)
            return Response(
                content='{"detail":"Rate limit exceeded. Please wait a moment before trying again."}',
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                media_type="application/json",
                headers={"Retry-After": str(decision.retry_after)},
            )

    start_time = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start_time) * 1000

    # SA-10: Log only method, path, status, and duration (NEVER raw images or biometrics)
    logger.info(
        "%s %s -> %s (%.1fms)",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


@app.middleware("http")
async def security_and_cache_headers_middleware(request: Request, call_next):
    """
    Add baseline security headers at the app layer so a deployment without a
    reverse proxy still gets them. API responses are never cached because they
    derive from an uploaded photo; static assets can be cached briefly.
    """
    forwarded_proto = (
        request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    )
    if (
        FORCE_HTTPS
        and request.url.path != "/health"
        and forwarded_proto == "http"
    ):
        # Only trust an explicit proxy signal so internal health checks and local
        # requests are not redirected into a loop.
        response = RedirectResponse(
            str(request.url.replace(scheme="https")), status_code=308
        )
    else:
        response = await call_next(request)

    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault(
        "Permissions-Policy", "camera=(self), microphone=(), geolocation=()"
    )
    response.headers.setdefault(
        "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
    )

    path = request.url.path
    docs_policy = path.startswith("/docs") or path.startswith("/redoc")
    response.headers.setdefault(
        "Content-Security-Policy",
        DOCS_CONTENT_SECURITY_POLICY if docs_policy else APP_CONTENT_SECURITY_POLICY,
    )

    if path.startswith("/api/") or path == "/health":
        response.headers.setdefault("Cache-Control", "no-store")
    elif path.startswith(("/static/", "/assets/")):
        response.headers.setdefault("Cache-Control", "public, max-age=3600")
    else:
        response.headers.setdefault("Cache-Control", "no-cache")

    return response


# Pipeline Services (Lazy Singletons)
_extractor: Optional[FaceLandmarkExtractor] = None
_classifier: Optional[FaceShapeClassifier] = None
_quality_checker: Optional[QualityChecker] = None
_ranker: Optional[RecommendationRanker] = None
_explanation_engine: Optional[LLMPolishedExplanationEngine] = None


def get_extractor() -> FaceLandmarkExtractor:
    global _extractor
    if _extractor is None:
        _extractor = FaceLandmarkExtractor()
    return _extractor


def get_classifier() -> FaceShapeClassifier:
    global _classifier
    if _classifier is None:
        _classifier = FaceShapeClassifier()
    return _classifier


def get_quality_checker() -> QualityChecker:
    global _quality_checker
    if _quality_checker is None:
        _quality_checker = QualityChecker()
    return _quality_checker


def get_ranker() -> RecommendationRanker:
    global _ranker
    if _ranker is None:
        _ranker = RecommendationRanker(catalog=load_catalog())
    return _ranker


def get_explanation_engine() -> LLMPolishedExplanationEngine:
    global _explanation_engine
    if _explanation_engine is None:
        _explanation_engine = LLMPolishedExplanationEngine()
    return _explanation_engine


# Request / Response Models
FaceShape = Literal["oval", "round", "square", "oblong", "heart", "diamond"]
HairTexture = Literal["straight", "wavy", "curly", "coily"]
MaintenanceLevel = Literal["low", "medium", "high"]

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_IMAGE_DIMENSION = 10_000


class QualityIssueModel(BaseModel):
    code: str
    message: str
    severity: str


class FaceMapModel(BaseModel):
    """Normalized [x, y] points, returned only to the visitor who sent the photo."""

    outline: list[list[float]]
    lines: dict[str, list[list[float]]]


class PhotoAnalysisResponse(BaseModel):
    passed: bool
    primary_error: Optional[str] = None
    face_shape: Optional[str] = None
    confidence: Optional[float] = None
    probabilities: Optional[dict[str, float]] = None
    face_map: Optional[FaceMapModel] = None
    measurements: Optional[dict[str, float]] = None
    metrics: dict[str, float] = Field(default_factory=dict)
    issues: list[QualityIssueModel] = Field(default_factory=list)


class RecommendRequest(BaseModel):
    face_shape: FaceShape
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    probabilities: Optional[dict[FaceShape, float]] = None
    hair_texture: HairTexture
    maintenance_preference: MaintenanceLevel
    top_n: int = Field(default=5, ge=1, le=30)

    @field_validator("probabilities")
    @classmethod
    def validate_probabilities(cls, value):
        if value is None:
            return value
        if not value:
            raise ValueError("probabilities must not be empty when provided")
        for shape, probability in value.items():
            if not 0.0 <= probability <= 1.0:
                raise ValueError(
                    f"probability for '{shape}' must be between 0 and 1"
                )
        return value


class ExplainRequest(BaseModel):
    style_id: str = Field(min_length=1, max_length=100, pattern=r"^[a-z0-9-]+$")
    face_shape: FaceShape
    hair_texture: HairTexture
    maintenance_preference: MaintenanceLevel
    compatibility_percentage: int = Field(default=90, ge=0, le=100)


MODEL_META_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "models",
    "face_shape_classifier_meta.json",
)


@lru_cache(maxsize=1)
def get_model_status() -> dict[str, str]:
    """Expose model provenance so operators cannot mistake the baseline for a
    validated classifier. Falls back to 'unknown' when metadata is unavailable."""
    try:
        with open(MODEL_META_PATH, encoding="utf-8") as handle:
            meta = json.load(handle)
    except (OSError, ValueError):
        meta = {}

    if not isinstance(meta, dict):
        meta = {}

    validation = meta.get("real_photo_validation") or {}
    if isinstance(validation, dict):
        validation_status = validation.get("status", "unknown")
    else:
        validation_status = validation

    return {
        "training_data_source": str(meta.get("training_data_source", "unknown")),
        "real_photo_validation": str(validation_status or "unknown"),
    }


@app.get("/health")
def health_check():
    engine = get_explanation_engine()
    return {
        "status": "ok",
        "service": "HairSense API",
        "version": "1.0.0",
        "explanation_mode": "llm" if engine.enabled else "template",
        "rate_limit_backend": rate_limiter.backend,
        "preview_available": tryon.api_key() is not None,
        "model": get_model_status(),
    }


@app.get("/api/styles")
def list_styles():
    """Return full hairstyle catalog."""
    catalog = load_catalog()
    return [
        {
            "id": s.id,
            "name": s.name,
            "description": s.description,
            "compatible_face_shapes": list(s.compatible_face_shapes),
            "compatible_hair_textures": list(s.compatible_hair_textures),
            "maintenance_level": s.maintenance_level,
            "hair_length": s.hair_length,
        }
        for s in catalog
    ]


def read_upload_image(file: UploadFile) -> Image.Image:
    """Validate an uploaded photo and decode it in memory, upright and in RGB."""
    # File validation: MIME type check
    valid_content_types = {"image/jpeg", "image/jpg", "image/png"}
    if file.content_type not in valid_content_types:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported file format. Please upload a JPEG or PNG image.",
        )

    # Read at most one byte past the limit so oversized uploads are not spooled
    # into memory in full.
    contents = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File size exceeds the 10 MB limit.",
        )

    # Decode in memory and apply EXIF orientation before feature extraction.
    try:
        with Image.open(BytesIO(contents)) as image:
            image = ImageOps.exif_transpose(image)
            width, height = image.size
            if width <= 0 or height <= 0:
                raise ValueError("Image has invalid dimensions")
            if (
                width > MAX_IMAGE_DIMENSION
                or height > MAX_IMAGE_DIMENSION
                or width * height > MAX_IMAGE_PIXELS
            ):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=(
                        "Image dimensions are too large. Please upload an image "
                        "under 40 megapixels and 10,000 pixels per side."
                    ),
                )
            return image.convert("RGB")
    except HTTPException:
        raise
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        ValueError,
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to decode uploaded image file.",
        )


@app.post("/api/analyze-photo", response_model=PhotoAnalysisResponse)
def analyze_photo(file: UploadFile = File(...)):
    """
    BE-001 & BE-002: Upload photo, run quality checks, extract landmarks, classify face shape.
    BE-008: Ephemeral processing in memory (photo is never saved to disk).

    Declared as a sync endpoint so FastAPI runs the CPU-bound OpenCV/MediaPipe/ONNX
    work in its threadpool instead of blocking the event loop.
    """
    rgb_image = read_upload_image(file)
    image_bgr = cv2.cvtColor(np.asarray(rgb_image), cv2.COLOR_RGB2BGR)

    if image_bgr is None or image_bgr.size == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unable to decode uploaded image file.",
        )

    checker = get_quality_checker()
    extractor = get_extractor()
    classifier = get_classifier()

    # Extract landmarks once and reuse the result for quality checks and
    # classification (previously MediaPipe ran twice per request).
    detection = extractor.extract(image_bgr)
    quality_result = checker.assess(image_bgr, detection=detection)

    issues_out = [
        QualityIssueModel(
            code=issue.code.value,
            message=issue.message,
            severity=issue.severity.value,
        )
        for issue in quality_result.issues
    ]

    if not quality_result.passed:
        return PhotoAnalysisResponse(
            passed=False,
            primary_error=quality_result.primary_error,
            metrics=quality_result.metrics,
            issues=issues_out,
        )

    face = detection.single_face
    if face is None:
        return PhotoAnalysisResponse(
            passed=False,
            primary_error="Could not isolate a single face for classification.",
            metrics=quality_result.metrics,
            issues=issues_out,
        )

    classification = classifier.classify(face)

    return PhotoAnalysisResponse(
        passed=True,
        face_shape=classification.shape,
        confidence=classification.confidence,
        probabilities=classification.probabilities,
        face_map=extract_face_map(face),
        measurements=extract_face_shape_features(face),
        metrics=quality_result.metrics,
        issues=issues_out,
    )


@app.post("/api/recommend")
def recommend_hairstyles(req: RecommendRequest):
    """
    BE-003: Generate ranked hairstyle recommendations for face shape and user preferences.
    """
    probs = req.probabilities or {req.face_shape.lower(): req.confidence}
    rec_input = extract_recommendation_features(
        face_shape=req.face_shape,
        confidence=req.confidence,
        probabilities=probs,
        hair_texture=req.hair_texture,
        maintenance_preference=req.maintenance_preference,
    )

    ranker = get_ranker()
    recommendations = ranker.recommend(rec_input, top_n=req.top_n)

    return [
        {
            "rank": item.rank,
            "style_id": item.style.id,
            "style_name": item.style.name,
            "description": item.style.description,
            "hair_length": item.style.hair_length,
            "compatibility_score": item.compatibility_score,
            "compatibility_percentage": item.compatibility_percentage,
            "score_breakdown": {
                "face_shape": item.score_breakdown.face_shape_score,
                "texture": item.score_breakdown.texture_score,
                "maintenance": item.score_breakdown.maintenance_score,
                "specificity": item.score_breakdown.specificity_score,
                "maintenance_fit": item.score_breakdown.maintenance_fit_score,
            },
            "barber_sheet": {
                "sides_guard": item.style.barber_sheet.sides_guard,
                "top_length": item.style.barber_sheet.top_length,
                "texture_technique": item.style.barber_sheet.texture_technique,
                "finish_product": item.style.barber_sheet.finish_product,
                "maintenance_interval_weeks": item.style.barber_sheet.maintenance_interval_weeks,
            },
        }
        for item in recommendations
    ]


@app.post("/api/explain")
def explain_hairstyle(req: ExplainRequest):
    """
    BE-004: Generate plain-language explanation for why a hairstyle matches the user.
    """
    catalog = load_catalog()
    style = next((s for s in catalog if s.id == req.style_id), None)
    if style is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Hairstyle with id '{req.style_id}' not found.",
        )

    engine = get_explanation_engine()
    exp_input = ExplanationInput(
        style_name=style.name,
        style_description=style.description,
        face_shape=req.face_shape,
        hair_texture=req.hair_texture,
        maintenance_preference=req.maintenance_preference,
        compatibility_percentage=req.compatibility_percentage,
    )
    res = engine.generate(exp_input)

    return {
        "headline": res.headline,
        "why_it_works": res.why_it_works,
        "styling_tip": res.styling_tip,
        "full_text": res.full_text,
    }


@app.get("/api/barber-sheet/{style_id}")
def get_barber_sheet(style_id: str):
    """
    BE-005: Retrieve barber instruction card for a given style.
    """
    catalog = load_catalog()
    style = next((s for s in catalog if s.id == style_id), None)
    if style is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Hairstyle with id '{style_id}' not found.",
        )

    card = BarberSheetGenerator.generate(style)
    return {
        "style_id": card.style_id,
        "style_name": card.style_name,
        "sides_and_back": card.sides_and_back,
        "top_and_crown": card.top_and_crown,
        "texture_and_technique": card.texture_and_technique,
        "styling_and_finish": card.styling_and_finish,
        "maintenance_interval_weeks": card.maintenance_interval_weeks,
        "summary_text": card.summary_text,
    }


@app.post("/api/preview")
def preview_haircut(
    file: UploadFile = File(...),
    style_id: str = Form(...),
    consent: bool = Form(False),
):
    """
    Show one catalog cut on the visitor's photo. The photo goes to Google, so
    consent is required here and not only in the page.
    """
    if not consent:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Agree to send your photo to Google before asking for a preview.",
        )
    key = tryon.api_key()
    if not key:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Previews are not switched on.",
        )
    style = next((s for s in load_catalog() if s.id == style_id), None)
    if style is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Hairstyle with id '{style_id}' not found.",
        )

    # Re-encoding drops EXIF data (including GPS) before the photo leaves.
    buffer = BytesIO()
    read_upload_image(file).save(buffer, "PNG")
    buffer.seek(0)
    photo = tryon.prepare_photo(buffer)

    if not preview_limiter.check("tryon-daily").allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Today's previews are used up. Please try again tomorrow.",
        )

    try:
        result = tryon.request_preview(key, photo, tryon.build_prompt(style))
    except Exception as exc:
        # Log the kind of failure only: the reply could echo request content.
        logger.warning(
            "Preview failed: %s %s", type(exc).__name__, getattr(exc, "code", "")
        )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="The preview could not be made. Please try again.",
        )
    media_type = "image/png" if result.startswith(b"\x89PNG") else "image/jpeg"
    return Response(content=result, media_type=media_type)

# Registered last so it never shadows /health or the API routes.
if os.path.exists(FRONTEND_DIR):

    @app.get("/{name}", include_in_schema=False)
    def serve_frontend_page(name: str):
        if name not in FRONTEND_PAGES:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND)
        return FileResponse(os.path.join(FRONTEND_DIR, name))
