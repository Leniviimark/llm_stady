"""Build a simple local HTML gallery with 3 columns:

- input image
- edit prompt
- edited image

Reads `results/final_results.json` and writes `results/gallery.html`.
The output uses relative paths so it can be opened from disk in a browser.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

from src import config
from src.utils import setup_logging


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _rel_from_results(path_str: str) -> str:
    # `gallery.html` is written into `results/`, while paths in JSON are relative to repo root.
    # Convert `data/input/x.jpg` -> `../data/input/x.jpg`
    p = Path(path_str).as_posix().lstrip("/")
    return "../" + p


def build_html(rows: list[dict[str, Any]], *, title: str) -> str:
    head = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <style>
    :root {{
      color-scheme: light dark;
      --border: rgba(127,127,127,.35);
      --muted: rgba(127,127,127,.8);
    }}
    body {{
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
      margin: 24px;
      line-height: 1.35;
    }}
    header {{
      display: flex;
      gap: 16px;
      align-items: baseline;
      justify-content: space-between;
      margin-bottom: 18px;
      flex-wrap: wrap;
    }}
    h1 {{ font-size: 18px; margin: 0; }}
    .meta {{ color: var(--muted); font-size: 13px; }}
    table {{
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      background: rgba(127,127,127,.06);
    }}
    thead th {{
      position: sticky;
      top: 0;
      z-index: 1;
      background: rgba(127,127,127,.12);
      border-bottom: 1px solid var(--border);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: .04em;
      padding: 10px 12px;
      text-align: left;
    }}
    tbody td {{
      vertical-align: top;
      border-top: 1px solid var(--border);
      border-right: 1px solid var(--border);
      padding: 12px;
    }}
    tbody td:last-child {{ border-right: 0; }}
    .col-img {{ width: 40%; }}
    .col-prompt {{ width: 20%; }}
    .col-edited {{ width: 40%; }}
    .row-meta {{
      display: flex;
      gap: 10px;
      justify-content: space-between;
      align-items: baseline;
      margin-bottom: 8px;
      font-size: 12px;
      color: var(--muted);
    }}
    .row-meta .id {{ font-weight: 600; color: inherit; }}
    .label {{
      font-size: 12px;
      color: var(--muted);
      margin-bottom: 8px;
      text-transform: uppercase;
      letter-spacing: .04em;
    }}
    img {{
      max-width: 100%;
      width: 100%;
      height: 320px;
      display: block;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: rgba(127,127,127,.08);
      object-fit: contain;
    }}
    .prompt {{
      white-space: pre-wrap;
      font-size: 14px;
    }}
    .path {{
      margin-top: 8px;
      font-size: 12px;
      color: var(--muted);
      word-break: break-all;
    }}
    .empty {{
      color: var(--muted);
      font-size: 13px;
      padding: 12px;
      border: 1px dashed var(--border);
      border-radius: 8px;
    }}
  </style>
</head>
<body>
<header>
  <h1>{html.escape(title)}</h1>
  <div class="meta">Rows: {len(rows)} • Open this file from <code>results/</code></div>
</header>
"""

    parts: list[str] = [head]
    parts.append("<table>")
    parts.append("<thead><tr>")
    parts.append('<th class="col-img">Input</th>')
    parts.append('<th class="col-prompt">Prompt</th>')
    parts.append('<th class="col-edited">Edited</th>')
    parts.append("</tr></thead>")
    parts.append("<tbody>")
    for r in rows:
        image_id = str(r.get("image_id") or "")
        status = str(r.get("status") or "")
        src = str(r.get("source_image") or "")
        edited = r.get("edited_image")
        prompt = str(r.get("edit_prompt") or "")

        src_rel = _rel_from_results(src) if src else ""
        edited_rel = _rel_from_results(str(edited)) if edited else ""

        parts.append("<tr>")

        # Input column
        parts.append("<td>")
        parts.append(
            f'<div class="row-meta"><span class="id">{html.escape(image_id)}</span>'
            f"<span>{html.escape(status)}</span></div>"
        )
        if src_rel:
            parts.append(f'<a href="{html.escape(src_rel)}" target="_blank" rel="noreferrer">')
            parts.append(f'<img src="{html.escape(src_rel)}" alt="input {html.escape(image_id)}" />')
            parts.append("</a>")
            parts.append(f'<div class="path"><code>{html.escape(src)}</code></div>')
        else:
            parts.append('<div class="empty">No source_image</div>')
        parts.append("</td>")

        # Prompt column
        parts.append("<td>")
        prompt_html = html.escape(prompt) if prompt else '<span class="empty">Empty prompt</span>'
        parts.append(f'<div class="prompt">{prompt_html}</div>')
        parts.append("</td>")

        # Edited column
        parts.append("<td>")
        parts.append(
            f'<div class="row-meta"><span class="id">{html.escape(image_id)}</span>'
            f"<span>{html.escape(status)}</span></div>"
        )
        if edited_rel:
            parts.append(f'<a href="{html.escape(edited_rel)}" target="_blank" rel="noreferrer">')
            parts.append(f'<img src="{html.escape(edited_rel)}" alt="edited {html.escape(image_id)}" />')
            parts.append("</a>")
            parts.append(f'<div class="path"><code>{html.escape(str(edited))}</code></div>')
        else:
            parts.append('<div class="empty">No edited_image</div>')
        parts.append("</td>")

        parts.append("</tr>")

    parts.append("</tbody></table></body></html>")
    return "\n".join(parts)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build HTML gallery from final_results.json.")
    p.add_argument("--in", dest="in_path", default=str(Path(config.RESULTS_DIR) / "final_results.json"))
    p.add_argument("--out", dest="out_path", default=str(Path(config.RESULTS_DIR) / "gallery.html"))
    p.add_argument("--title", default="Image edit gallery")
    p.add_argument("--only-success", action="store_true", help="Include only rows with status == 'success'.")
    p.add_argument("--limit", type=int, default=0, help="Limit number of rows (0 = no limit).")
    return p.parse_args()


def run(*, in_path: str, out_path: str, title: str, only_success: bool = False, limit: int = 0) -> str:
    root = config.PROJECT_ROOT
    in_file = (root / in_path).resolve()
    out_file = (root / out_path).resolve()

    rows_raw = _load_json(in_file)
    if not isinstance(rows_raw, list):
        raise ValueError(f"Expected a JSON list in {in_file}, got {type(rows_raw).__name__}")
    rows: list[dict[str, Any]] = [r for r in rows_raw if isinstance(r, dict)]

    if only_success:
        rows = [r for r in rows if str(r.get("status") or "") == "success"]
    if limit and limit > 0:
        rows = rows[:limit]

    html_text = build_html(rows, title=title)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(html_text, encoding="utf-8")
    return str(out_file)


def main() -> None:
    setup_logging()
    args = parse_args()
    wrote = run(
        in_path=str(args.in_path),
        out_path=str(args.out_path),
        title=str(args.title),
        only_success=bool(args.only_success),
        limit=int(args.limit or 0),
    )
    print(f"wrote: {wrote}")


if __name__ == "__main__":
    main()

