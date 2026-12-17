"""Serve a local labeling page for one blind reviewer sheet.

Each reviewer runs their own copy against their own sheet. The server only
reads and writes that sheet and serves the packet's review images; it never
opens ``coordinator_only/`` or the other reviewer's sheet, so the review stays
blind. It listens on 127.0.0.1 only.

Example:
    python scripts/label_review_server.py --sheet a
    python scripts/label_review_server.py --sheet b --port 8766
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from scripts.analyze_face_shape_label_review import (  # noqa: E402
    DEFAULT_PACKET,
    LABELS,
    POSES,
    VISIBILITY,
)

CHOICES = {
    "label": LABELS,
    "outline_visibility": VISIBILITY,
    "pose": POSES,
    "confidence_1_to_3": ("1", "2", "3"),
}
TEXT_FIELDS = ("subject_id", "subject_id_source", "review_notes")
IMAGE_NAME = re.compile(r"^R\d{4}\.jpg$")
MAX_BODY_BYTES = 8_192
MAX_TEXT_LENGTH = 500


def read_sheet(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)
    missing = {"review_id", "image_file", *CHOICES, *TEXT_FIELDS}.difference(fields)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(sorted(missing))}")
    return fields, rows


def clean_update(update: dict) -> dict[str, str]:
    """Validate one row's edits. Blank values are allowed so a row can be saved half-done."""
    if not isinstance(update, dict):
        raise ValueError("Expected a JSON object.")
    cleaned: dict[str, str] = {}
    for field, allowed in CHOICES.items():
        value = str(update.get(field) or "").strip().lower()
        if value and value not in allowed:
            raise ValueError(f"{field} must be one of {', '.join(allowed)}.")
        cleaned[field] = value
    for field in TEXT_FIELDS:
        value = " ".join(str(update.get(field) or "").split())
        if len(value) > MAX_TEXT_LENGTH:
            raise ValueError(f"{field} is longer than {MAX_TEXT_LENGTH} characters.")
        cleaned[field] = value
    return cleaned


def save_row(path: Path, review_id: str, update: dict) -> dict[str, str]:
    cleaned = clean_update(update)
    fields, rows = read_sheet(path)
    matches = [row for row in rows if row["review_id"] == review_id]
    if len(matches) != 1:
        raise KeyError(review_id)
    matches[0].update(cleaned)
    # Write a temp file then swap it in, so a crash never leaves a half-written sheet.
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)
    return matches[0]


def make_handler(sheet: Path, images_dir: Path) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass  # keep the console quiet; nothing here needs logging

        def _send(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, payload: object) -> None:
            self._send(status, json.dumps(payload).encode(), "application/json")

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif self.path == "/api/rows":
                _, rows = read_sheet(sheet)
                self._json(200, {"sheet": sheet.name, "rows": rows, "choices": CHOICES})
            elif self.path.startswith("/images/") and IMAGE_NAME.match(self.path[8:]):
                image = images_dir / self.path[8:]
                if image.is_file():
                    self._send(200, image.read_bytes(), "image/jpeg")
                else:
                    self._json(404, {"error": "Image not found."})
            else:
                self._json(404, {"error": "Not found."})

        def do_POST(self) -> None:
            if not self.path.startswith("/api/rows/"):
                self._json(404, {"error": "Not found."})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                self._json(413, {"error": "Request too large."})
                return
            try:
                update = json.loads(self.rfile.read(length) or b"{}")
                row = save_row(sheet, self.path[len("/api/rows/"):], update)
            except KeyError:
                self._json(404, {"error": "Unknown review_id."})
            except (ValueError, json.JSONDecodeError) as exc:
                self._json(400, {"error": str(exc)})
            except PermissionError:
                self._json(409, {"error": f"Cannot write {sheet.name}. Close it in Excel and retry."})
            else:
                self._json(200, {"row": row})

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sheet", choices=("a", "b"), required=True, help="Which reviewer sheet.")
    parser.add_argument("--packet", type=Path, default=DEFAULT_PACKET)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    sheet = args.packet / f"annotator_{args.sheet}.csv"
    read_sheet(sheet)  # fail fast on a missing or malformed sheet
    server = HTTPServer(("127.0.0.1", args.port), make_handler(sheet, args.packet / "images"))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Labeling {sheet.name} at {url}  (Ctrl+C to stop; every answer saves as you go)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>HairSense label review</title>
<style>
  :root { --ink:#1d2430; --muted:#5b6575; --line:#d8dde5; --accent:#2f6fb0; --done:#2e7d4f; --bg:#f6f7f9; }
  * { box-sizing:border-box; }
  body { margin:0; font:15px/1.45 system-ui, sans-serif; color:var(--ink); background:var(--bg); }
  header { display:flex; flex-wrap:wrap; gap:12px; align-items:center; padding:10px 20px; background:#fff; border-bottom:1px solid var(--line); }
  header h1 { font-size:17px; margin:0 12px 0 0; }
  .progress { flex:1; min-width:180px; height:8px; background:var(--line); border-radius:4px; overflow:hidden; }
  .progress span { display:block; height:100%; background:var(--done); width:0; }
  button { font:inherit; padding:6px 12px; border:1px solid var(--line); border-radius:6px; background:#fff; cursor:pointer; }
  button.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
  button:focus-visible, input:focus-visible, select:focus-visible { outline:3px solid #8fb8e6; outline-offset:1px; }
  main { display:grid; grid-template-columns:minmax(0,1fr) 400px; gap:20px; padding:20px; max-width:1300px; margin:0 auto; }
  .photo { background:#fff; border:1px solid var(--line); border-radius:8px; padding:12px; text-align:center; }
  .photo img { max-width:100%; max-height:calc(100vh - 170px); object-fit:contain; }
  .photo p { margin:8px 0 0; color:var(--muted); }
  form { background:#fff; border:1px solid var(--line); border-radius:8px; padding:14px 16px; }
  fieldset { border:0; padding:0; margin:0 0 14px; }
  legend { font-weight:600; margin-bottom:6px; }
  .opts { display:flex; flex-wrap:wrap; gap:6px; }
  .opts label { display:flex; align-items:center; gap:5px; padding:4px 9px; border:1px solid var(--line); border-radius:6px; cursor:pointer; }
  .opts label:has(input:checked) { border-color:var(--accent); background:#e8f1fb; }
  .opts kbd { font-size:11px; color:var(--muted); }
  .text label { display:block; font-size:13px; color:var(--muted); margin-top:6px; }
  .text input { width:100%; font:inherit; padding:5px 8px; border:1px solid var(--line); border-radius:6px; }
  #status { min-height:1.4em; margin:10px 0 0; font-size:13px; }
  #status.error { color:#b3261e; font-weight:600; }
  details { margin-top:12px; font-size:13px; color:var(--muted); }
  details table { border-collapse:collapse; margin-top:6px; }
  details td { border-top:1px solid var(--line); padding:4px 6px; vertical-align:top; }
  @media (max-width:900px) { main { grid-template-columns:1fr; } }
</style>
</head>
<body>
<header>
  <h1>Label review: <span id="sheet">…</span></h1>
  <button type="button" id="prev">← Prev</button>
  <span id="position" aria-live="polite">…</span>
  <button type="button" id="next">Next →</button>
  <button type="button" id="jump">First unfinished</button>
  <div class="progress" role="progressbar" aria-label="Rows complete" aria-valuemin="0" id="bar"><span></span></div>
  <span id="count">…</span>
</header>
<main>
  <section class="photo">
    <img id="photo" alt="Face photo to review">
    <p id="rid"></p>
  </section>
  <form id="form">
    <div id="groups"></div>
    <div class="text">
      <label for="subject_id">Subject ID (from records only, else "unknown")</label>
      <input id="subject_id" name="subject_id" autocomplete="off">
      <label for="subject_id_source">Subject ID source</label>
      <input id="subject_id_source" name="subject_id_source" autocomplete="off">
      <label for="review_notes">Notes</label>
      <input id="review_notes" name="review_notes" autocomplete="off">
    </div>
    <p><button type="submit" class="primary">Save &amp; next (Enter)</button></p>
    <p id="status" role="status"></p>
    <details>
      <summary>Shortcuts and class cues</summary>
      <p>Keys work when no text box is focused. ← / → move (saving first). Enter saves and moves on.</p>
      <table>
        <tr><td>Oval</td><td>Longer than wide; cheekbones widest; forehead and jaw narrow gently; rounded chin.</td></tr>
        <tr><td>Round</td><td>Length and width similar; full cheeks; soft, rounded jaw and chin.</td></tr>
        <tr><td>Square</td><td>Forehead, cheek, jaw similar width; broad or angular jaw corners; not elongated.</td></tr>
        <tr><td>Oblong</td><td>Clearly longer than wide; widths similar; straighter sides than oval.</td></tr>
        <tr><td>Heart</td><td>Forehead or temples wider than jaw; tapers to a narrow or pointed chin.</td></tr>
        <tr><td>Diamond</td><td>Cheekbones widest; forehead and jaw narrower; chin often narrow or pointed.</td></tr>
      </table>
      <p>Ignore hair and facial hair. Use "unclear" rather than guessing. Full rubric: 07_Face_Shape_Labeling_Guide.md.</p>
    </details>
  </form>
</main>
<script>
const GROUPS = [
  { field: "label", title: "Face shape", keys: "1234567" },
  { field: "outline_visibility", title: "Outline visibility", keys: "asd" },
  { field: "pose", title: "Pose", keys: "zxcv" },
  { field: "confidence_1_to_3", title: "Confidence (1 low – 3 high)", keys: "qwe" },
];
const TEXT = ["subject_id", "subject_id_source", "review_notes"];
let rows = [], index = 0, dirty = false;
const $ = (id) => document.getElementById(id);
const form = $("form"), statusEl = $("status");

function complete(row) { return GROUPS.every((g) => row[g.field]); }

function say(message, isError = false) {
  statusEl.textContent = message;
  statusEl.className = isError ? "error" : "";
}

function buildGroups(choices) {
  $("groups").innerHTML = GROUPS.map((g) => `
    <fieldset><legend>${g.title}</legend><div class="opts">
      ${choices[g.field].map((value, i) => `
        <label><input type="radio" name="${g.field}" value="${value}"> ${value.replace("_", " ")}
        ${g.keys[i] ? `<kbd>${g.keys[i]}</kbd>` : ""}</label>`).join("")}
    </div></fieldset>`).join("");
}

function render() {
  const row = rows[index];
  $("photo").src = "/" + row.image_file.replace(/^\/+/, "");
  $("rid").textContent = row.review_id;
  $("position").textContent = `${index + 1} / ${rows.length}`;
  for (const g of GROUPS) {
    for (const input of form.elements[g.field]) input.checked = input.value === row[g.field];
  }
  for (const f of TEXT) form.elements[f].value = row[f] || "";
  if (!row.subject_id) form.elements.subject_id.value = "unknown";
  const done = rows.filter(complete).length;
  $("count").textContent = `${done} / ${rows.length} complete`;
  $("bar").setAttribute("aria-valuemax", rows.length);
  $("bar").setAttribute("aria-valuenow", done);
  $("bar").firstElementChild.style.width = `${(100 * done) / rows.length}%`;
  dirty = false;
}

async function save() {
  if (!dirty) return true;
  const data = Object.fromEntries(new FormData(form));
  const i = index, row = rows[i];
  try {
    const response = await fetch(`/api/rows/${encodeURIComponent(row.review_id)}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data),
    });
    const body = await response.json();
    if (!response.ok) throw new Error(body.error || response.statusText);
    rows[i] = body.row;
    dirty = false;
    say(`Saved ${row.review_id}.`);
    return true;
  } catch (error) {
    say(`Not saved: ${error.message}`, true);
    return false;
  }
}

// One save or move at a time; keys pressed mid-save would otherwise land on the wrong row.
let busy = false;
async function exclusive(task) {
  if (busy || !rows.length) return;
  busy = true;
  try { await task(); } finally { busy = false; }
}

function go(target) {
  return exclusive(async () => {
    if (!(await save())) return;
    index = Math.max(0, Math.min(rows.length - 1, target));
    render();
  });
}

form.addEventListener("change", () => { dirty = true; });
form.addEventListener("input", () => { dirty = true; });
form.addEventListener("submit", (event) => {
  event.preventDefault();
  exclusive(async () => {
    dirty = true; // Enter always saves, so the default "unknown" subject ID is written too
    const row = rows[index];
    if (!(await save())) return;
    if (!complete(rows[index])) { say(`${row.review_id} saved, but some answers are still blank.`, true); return; }
    if (index < rows.length - 1) { index += 1; render(); } else { render(); say("That was the last photo."); }
  });
});
$("prev").addEventListener("click", () => go(index - 1));
$("next").addEventListener("click", () => go(index + 1));
$("jump").addEventListener("click", () => {
  const next = rows.findIndex((r) => !complete(r));
  if (next === -1) say("Every row is complete.");
  else go(next);
});
document.addEventListener("keydown", (event) => {
  if (event.target.matches("input[type=text], input:not([type])") || event.ctrlKey || event.metaKey || event.altKey) return;
  if (busy || !rows.length) { event.preventDefault(); return; }
  if (event.key === "ArrowLeft") { event.preventDefault(); go(index - 1); return; }
  if (event.key === "ArrowRight") { event.preventDefault(); go(index + 1); return; }
  if (event.key === "Enter" && !event.target.matches("button, summary, input")) {
    event.preventDefault();
    form.requestSubmit();
    return;
  }
  for (const g of GROUPS) {
    const i = g.keys.indexOf(event.key.toLowerCase());
    if (i !== -1 && form.elements[g.field][i]) {
      form.elements[g.field][i].checked = true;
      dirty = true;
      return;
    }
  }
});
window.addEventListener("beforeunload", (event) => { if (dirty) event.preventDefault(); });

fetch("/api/rows").then((r) => r.json()).then((data) => {
  rows = data.rows;
  $("sheet").textContent = data.sheet;
  buildGroups(data.choices);
  const first = rows.findIndex((r) => !complete(r));
  index = first === -1 ? 0 : first;
  render();
}).catch((error) => say(`Could not load the sheet: ${error.message}`, true));
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
