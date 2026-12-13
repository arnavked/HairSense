"""Smoke-test a deployed HairSense instance.

Usage:
    python scripts/smoke_test_deployment.py https://hairsense.example.com

Checks the health endpoint, the frontend, the catalog API, cache/security
headers, and (optionally) the HTTP-to-HTTPS redirect. Exits non-zero on failure
so it can run as a post-deploy step in CI or a deploy hook.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request

USER_AGENT = "hairsense-smoke-test/1.0"


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def fetch(
    url: str, timeout: float, follow_redirects: bool = True
) -> tuple[int, dict[str, str], bytes]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    opener = urllib.request.urlopen if follow_redirects else _NO_REDIRECT_OPENER.open
    try:
        with opener(request, timeout=timeout) as response:
            return (
                response.status,
                {key.lower(): value for key, value in response.headers.items()},
                response.read(),
            )
    except urllib.error.HTTPError as exc:
        return (
            exc.code,
            {key.lower(): value for key, value in (exc.headers or {}).items()},
            exc.read(),
        )
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach {url}: {exc.reason}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url", help="Deployment root URL, for example https://app.example.com")
    parser.add_argument("--timeout", type=float, default=30.0, help="Per-request timeout in seconds")
    parser.add_argument(
        "--check-http-redirect",
        action="store_true",
        help="Also require http:// to redirect to https:// with 301/308",
    )
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        print(("OK   " if condition else "FAIL ") + message)
        if not condition:
            failures.append(message)

    try:
        status, headers, body = fetch(f"{base_url}/health", args.timeout)
    except RuntimeError as exc:
        print(f"FAIL {exc}")
        return 1

    check(status == 200, f"/health returns 200 (got {status})")
    check(headers.get("cache-control") == "no-store", "/health is not cached")
    check(
        headers.get("x-content-type-options") == "nosniff",
        "/health sets X-Content-Type-Options",
    )
    check(
        headers.get("strict-transport-security", "").startswith("max-age="),
        "/health sets HSTS",
    )
    check(
        "frame-ancestors 'none'" in headers.get("content-security-policy", ""),
        "/health sets a restrictive content security policy",
    )

    try:
        health = json.loads(body)
    except ValueError:
        health = {}
    check(health.get("status") == "ok", "/health reports status=ok")
    check(health.get("explanation_mode") in {"llm", "template"}, "/health reports explanation mode")
    check(
        health.get("rate_limit_backend") in {"memory", "redis"},
        "/health reports the rate-limit backend",
    )
    model = health.get("model") or {}
    check(bool(model.get("training_data_source")), "/health reports model provenance")
    check("real_photo_validation" in model, "/health reports real-photo validation status")

    status, headers, body = fetch(f"{base_url}/", args.timeout)
    check(status == 200, f"/ returns 200 (got {status})")
    check(b"HairSense" in body or b"HairMatch" in body, "/ serves the frontend")
    check(
        headers.get("x-content-type-options") == "nosniff",
        "/ sets X-Content-Type-Options",
    )

    status, headers, body = fetch(f"{base_url}/api/styles", args.timeout)
    check(status == 200, f"/api/styles returns 200 (got {status})")
    check(headers.get("cache-control") == "no-store", "/api/styles is not cached")
    try:
        styles = json.loads(body)
    except ValueError:
        styles = None
    check(isinstance(styles, list) and len(styles) > 0, "/api/styles returns a non-empty list")

    if args.check_http_redirect:
        http_url = "http://" + base_url.split("://", 1)[-1] + "/"
        status, headers, _ = fetch(http_url, args.timeout, follow_redirects=False)
        location = headers.get("location", "")
        check(status in {301, 308}, f"HTTP redirects with 301/308 (got {status})")
        check(location.startswith("https://"), "HTTP redirect points at HTTPS")

    if failures:
        print(f"\n{len(failures)} check(s) failed.")
        return 1

    print("\nAll deployment checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
