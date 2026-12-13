# HairSense — Feature Ticket List (V1)

**Version:** 1.1
**Status:** Updated to match the implemented V1 prototype
**Companion to:** 01_PRD_V1.md, 02_Technical_Architecture.md, 03_Security_Access_Document.md, 04_Frontend_Specification.md

---

## Notes on Structure

Tickets are grouped by area and roughly ordered by dependency. Status reflects the current repository state. Where a ticket is implemented but not production-ready, the note explains the caveat.

Legend: ✅ Done · 🔄 In Progress · ⬜ Not Started

---

## CV / ML

| ID | Ticket | Status | Notes |
|---|---|---|---|
| CV-001 | Face detection + landmark extraction | ✅ Done | MediaPipe FaceLandmarker. |
| CV-002 | Face-shape labeling tool for training data | ✅ Done | Labeling guide plus blind review packet scripts. |
| CV-003 | Train face-shape classifier (SVM/RF/MLP) | ✅ Done | Six-class ONNX baseline is trained on synthetic feature distributions; the five-class real-photo pilot is exploratory. |
| CV-004 | Export classifier to ONNX | ✅ Done | `models/face_shape_classifier.onnx` is the synthetic baseline served by the API. |
| CV-005 | Validate classifier accuracy on held-out real-photo set | 🔄 In Progress | Five-class pilot only (56.6% accuracy); no subject-disjoint six-class evaluation yet. |
| CV-006 | Image quality assessment: blur detection | ✅ Done | |
| CV-007 | Image quality assessment: lighting/exposure check | ✅ Done | |
| CV-008 | Image quality assessment: yaw angle check (from landmarks) | ✅ Done | Pose estimate is approximate. |
| CV-009 | Image quality assessment: occlusion + multiple-face detection | ✅ Done | |
| CV-010 | Wire quality assessment as a pre-check stage before classification | ✅ Done | |

## Recommendation Engine

| ID | Ticket | Status | Notes |
|---|---|---|---|
| RE-001 | Define hairstyle catalog JSON schema | ✅ Done | |
| RE-002 | Populate initial hairstyle catalog (target: ~30 entries) | ✅ Done | 30 entries. |
| RE-003 | Feature Extraction stage: combine classifier output + user inputs | ✅ Done | |
| RE-004 | Compatibility Scoring stage: weighted scoring function against catalog | ✅ Done | Secondary specificity and maintenance-interval signals break most ties; the style detail screen shows all five factor scores with their weights. |
| RE-005 | Ranking stage: sort and return top-N scored entries | ✅ Done | |
| RE-006 | Unit tests for scoring logic against known catalog entries | ✅ Done | |

## Explanation Engine

| ID | Ticket | Status | Notes |
|---|---|---|---|
| EX-001 | Define Explanation Engine interface (input/output contract) | ✅ Done | |
| EX-002 | V1 implementation: template + LLM polishing | ✅ Done | Template engine is the default/fallback; opt-in LLM polishing is implemented. |
| EX-003 | Confirm LLM provider and data-handling approach (per Security doc open question) | ✅ Done | Provider-agnostic OpenAI-compatible endpoint configured via environment; SA-11/SA-12 updated. |
| EX-004 | Prompt for explanation generation (face shape + texture + style → explanation text) | ✅ Done | Structured JSON prompt sends only non-identifying preference fields. |

## Barber Sheet

| ID | Ticket | Status | Notes |
|---|---|---|---|
| BS-001 | Define barber sheet fields per catalog entry (guard sizes, texture, finish, maintenance interval) | ✅ Done | |
| BS-002 | Barber Sheet Generator: populate template from selected catalog entry | ✅ Done | |

## Backend / API

| ID | Ticket | Status | Notes |
|---|---|---|---|
| BE-001 | Photo upload endpoint (with type/size validation) | ✅ Done | Validates MIME type, 10 MB size, pixel dimensions, and EXIF orientation. |
| BE-002 | Orchestration: quality check → classification → response | ✅ Done | Single landmark extraction per request; sync endpoint runs CPU work off the event loop. |
| BE-003 | Recommendation endpoint (inputs: face shape, texture, maintenance → ranked results) | ✅ Done | Enums, probability bounds, confidence range, and top_n range enforced with Pydantic. |
| BE-004 | Explanation endpoint | ✅ Done | Face shape, texture, maintenance, and compatibility percentage are validated. |
| BE-005 | Barber sheet endpoint | ✅ Done | |
| BE-006 | Rate limiting on upload/analysis endpoints | ✅ Done | `/api`-scoped limiter with stale-bucket pruning, `Retry-After`, and optional Redis backend (`HAIRSENSE_REDIS_URL`) for shared limits across workers/replicas. |
| BE-007 | Logging: ensure no raw photo/landmark data is logged (per SA-10) | ✅ Done | Client IPs are no longer logged. |
| BE-008 | Ensure photos are not persisted beyond request lifecycle (per SA-1) | ✅ Done | Upload spooling/temp files should be confirmed in deployment. API responses are also marked `Cache-Control: no-store`. |

## Frontend

| ID | Ticket | Status | Notes |
|---|---|---|---|
| FE-001 | Landing screen | ✅ Done | |
| FE-002 | Upload screen (with client-side pre-checks) | ✅ Done | |
| FE-003 | Quality check failure feedback screen | ✅ Done | |
| FE-004 | Questions screen (texture, maintenance) | ✅ Done | |
| FE-005 | Results dashboard (ranked list with scores) | ✅ Done | |
| FE-006 | Style detail screen (explanation) | ✅ Done | |
| FE-007 | Barber sheet screen | ✅ Done | Calls `/api/barber-sheet/{style_id}` with a local fallback. |
| FE-008 | Loading states across the flow | ✅ Done | |
| FE-009 | Error states (network failure, generic backend error) | ✅ Done | Explanation failures now show an explicit state. |
| FE-010 | Keyboard navigation, focus management, and screen-reader announcements | ✅ Done | Skip link, fieldset groups, focus moves to each screen heading, polite live status region. |
| FE-011 | Respect reduced-motion preferences | ✅ Done | CSS media query disables animation/transition; JS scroll falls back to instant. |
| FE-012 | In-app privacy notice | ✅ Done | Modal dialog covers in-memory processing, logs, exploratory estimates, and optional LLM fields. |

## Cross-Cutting

| ID | Ticket | Status | Notes |
|---|---|---|---|
| XC-001 | HTTPS/TLS on all endpoints | 🔄 In Progress | nginx TLS config and compose stack added under `deploy/`; Render blueprint provides managed HTTPS. Neither has been deployed to a public host yet. |
| XC-002 | End-to-end test: full flow from upload to barber sheet | ✅ Done | Passes; validates orchestration, not model accuracy. |
| XC-003 | Automated CI (lint + tests) | ✅ Done | GitHub Actions workflow added; runs Ruff and Pytest. |
| XC-004 | Containerized deployment | 🔄 In Progress | Dockerfile, `.dockerignore`, `docker-compose.yml`, nginx config, and a Render blueprint are included. CI builds the image, starts it, and runs the deployment smoke test; the stack has not been deployed to a public host yet. |

---

## Explicitly Not Ticketed (Future Roadmap, not V1)

Live camera/AR, 3D try-on, hair density/hairline/beard/skin-tone detection, growth simulator, celebrity matching, AI chat re-ranking, accounts/save-and-compare, barber/salon-facing tools.
