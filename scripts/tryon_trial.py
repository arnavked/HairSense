"""Trial: preview three catalog cuts on one photo with Gemini image editing.

Usage (sends the photo to Google; needs GEMINI_API_KEY in the environment or .env):
    python -m scripts.tryon_trial path/to/photo.jpg
    python -m scripts.tryon_trial path/to/photo.jpg --dry-run   # nothing is sent

Results go to data/processed/tryon/, which git ignores.
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.error
from pathlib import Path

from PIL import Image

from api.tryon import MODEL, ROOT, api_key, build_prompt, prepare_photo, request_preview
from recommendation.engine import load_catalog

OUTPUT_DIR = ROOT / "data" / "processed" / "tryon"
# One short fade, one quiff and one long cut.
CUTS = ("textured-crop-fade", "textured-quiff", "shoulder-length-layers")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("photo", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="show the prompts, send nothing")
    args = parser.parse_args(argv)

    if not args.photo.is_file():
        print(f"Photo not found: {args.photo}")
        return 1
    photo = prepare_photo(args.photo)
    catalog = {style.id: style for style in load_catalog()}

    if args.dry_run:
        for cut in CUTS:
            print(f"\n[{cut}]\n{build_prompt(catalog[cut])}")
        print(f"\nDry run: nothing sent. Photo would be {len(photo) // 1024} KB.")
        return 0

    key = api_key()
    if not key:
        print("Set GEMINI_API_KEY in .env first.")
        return 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Sending {args.photo.name} to Google ({MODEL}), {len(CUTS)} previews...")
    for cut in CUTS:
        try:
            result = request_preview(key, photo, build_prompt(catalog[cut]))
        except urllib.error.HTTPError as err:
            print(f"{cut}: HTTP {err.code}: {err.read().decode(errors='replace')[:600]}")
            return 1
        except (urllib.error.URLError, TimeoutError, RuntimeError) as err:
            print(f"{cut}: {err}")
            return 1
        with Image.open(io.BytesIO(result)) as image:
            out = OUTPUT_DIR / f"{args.photo.stem}-{cut}.{(image.format or 'png').lower()}"
        out.write_bytes(result)
        print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
