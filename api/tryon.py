"""Haircut preview: edit the hair in a photo with Gemini image editing."""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.request
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
MODEL = "gemini-nano-banana-3"
TIMEOUT_SECONDS = 55  # under the 60 s proxy default


def build_prompt(style) -> str:
    sheet = style.barber_sheet
    return (
        f"Edit only the hair of the person in this photo to a {style.name}. {style.description} "
        f"Sides: {sheet.sides_guard}. Top: {sheet.top_length}. Technique: {sheet.texture_technique}. "
        "Keep the face, skin tone, facial hair, expression, head shape, pose, clothing, lighting "
        "and background exactly as they are. The result must look like a real photograph."
    )


def prepare_photo(source) -> bytes:
    """Upright, at most 1280px, and re-encoded so EXIF data (including GPS) is not sent."""
    with Image.open(source) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        image.thumbnail((1280, 1280))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=92)
    return buffer.getvalue()


def find_image(node) -> str | None:
    """Return the base64 data of the first image block anywhere in the response."""
    if isinstance(node, dict):
        if node.get("type") == "image" and node.get("data"):
            return node["data"]
        node = list(node.values())
    if isinstance(node, list):
        for child in node:
            found = find_image(child)
            if found:
                return found
    return None


def request_preview(key: str, photo: bytes, prompt: str) -> bytes:
    body = {
        "model": MODEL,
        "input": [
            {"type": "text", "text": prompt},
            {"type": "image", "mime_type": "image/jpeg", "data": base64.b64encode(photo).decode()},
        ],
    }
    request = urllib.request.Request(
        URL,
        data=json.dumps(body).encode(),
        headers={
            "x-goog-api-key": key,
            "Content-Type": "application/json",
            "Api-Revision": "2026-05-20",
        },
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        reply = json.load(response)
    # The model's output sits under "steps"; searching only there never returns our own photo.
    data = find_image(reply.get("steps", reply.get("output")))
    if not data:
        raise RuntimeError(f"No image in the reply: {json.dumps(reply)[:600]}")
    return base64.b64decode(data)


def api_key() -> str | None:
    key = os.getenv("GEMINI_API_KEY")
    env_file = ROOT / ".env"
    if not key and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "GEMINI_API_KEY":
                key = value.strip().strip("\"'")
    return key or None
