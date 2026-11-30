"""Rebuild the demo page with the current template and your writing in content/.

Reuses the data inside an already built demo.html, so no retraining is needed.

Usage (from the project folder):
    python dev/rebuild_demo.py                                  # results/demo.html -> outputs/preview_demo.html
    python dev/rebuild_demo.py results/demo.html outputs/final_demo.html

Writing: each file in content/ fills one section, and content/notes/ fills the side panel.
Supported formatting: blank line between paragraphs, **bold**, *italic*, `code`,
[link text](https://...), lines starting with "- " (bullets) or "1. " (numbered),
"## " for a small heading, markdown tables (header row, then a |---| row). an <img ...> tag on its own line (its file must be saved in dev/assets/). HTML comments <!-- ... -->
are ignored. An empty file keeps the dashed placeholder (sections) or shows nothing (notes).
"""
import base64
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONTENT = ROOT / "content"
ASSETS = ROOT / "dev" / "assets"
LAYERS = ["conv1", "conv2", "conv3", "conv4", "output"]


def inline(text):
    text = html.escape(text, quote=False)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', text)
    return text


def figure(tag):
    """Turn an <img> tag (as GitHub's editor inserts it) into an image stored inside the page.

    The file must already be in dev/assets/, named after the last part of the image address.
    """
    attributes = dict(re.findall(r'(\w+)="([^"]*)"', tag))
    name = attributes.get("src", "").rstrip("/").split("/")[-1].split(".")[0]
    matches = sorted(ASSETS.glob(f"{name}.*")) if name else []
    if not matches:
        sys.exit(f"Image not found: save {attributes.get('src')} into dev/assets/ as {name}.png (or .jpg)")
    kind = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".gif": "gif"}[matches[0].suffix.lower()]
    data = base64.b64encode(matches[0].read_bytes()).decode()
    alt = attributes.get("alt", "")
    if alt in ("", "image"):
        alt = "Figure; see the caption below"
    width = f' width="{int(attributes["width"])}"' if attributes.get("width", "").isdigit() else ""
    return f'<div class="figure"><img src="data:image/{kind};base64,{data}" alt="{html.escape(alt)}"{width}></div>'


def markdown(text):
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S).strip()
    out = []
    for block in re.split(r"\n\s*\n", text):
        lines = [l.strip() for l in block.strip().splitlines() if l.strip()]
        if not lines:
            continue
        if len(lines) == 1 and re.fullmatch(r"<img\s[^>]*>", lines[0]):
            out.append(figure(lines[0]))
        elif len(lines) > 1 and all(l.startswith("|") for l in lines) and re.fullmatch(r"\|[\s:|-]+\|", lines[1]):
            rows = [[inline(c.strip()) for c in l.strip("|").split("|")] for l in [lines[0], *lines[2:]]]
            head = "".join(f"<th>{c}</th>" for c in rows[0])
            body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows[1:])
            out.append(f'<div style="overflow-x:auto"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')
        elif all(re.match(r"[-*] ", l) for l in lines):
            out.append("<ul>" + "".join(f"<li>{inline(l[2:])}</li>" for l in lines) + "</ul>")
        elif all(re.match(r"\d+\. ", l) for l in lines):
            out.append("<ol>" + "".join(f"<li>{inline(l.split(' ', 1)[1])}</li>" for l in lines) + "</ol>")
        elif lines[0].startswith("#"):
            out.append(f"<h3>{inline(lines[0].lstrip('#').strip())}</h3>")
            if lines[1:]:
                out.append(f"<p>{inline(' '.join(lines[1:]))}</p>")
        else:
            out.append(f"<p>{inline(' '.join(lines))}</p>")
    return "".join(out)


def read(path):
    return markdown(path.read_text(encoding="utf-8")) if path.exists() else ""


def fill(template):
    filled = []

    def slot(match):
        name = match.group(1)
        body = read(CONTENT / f"{name}.md")
        if not body:
            return match.group(0)
        filled.append(name)
        return f'<div class="prose">{body}</div>'

    # A slot may be followed by a dashed placeholder; slots without one show nothing until written.
    template = re.sub(r'<!--SLOT:(\w+)-->(?:\s*<div class="placeholder">.*?</div>)?', slot, template, flags=re.S)
    notes_dir = CONTENT / "notes"
    notes = {
        "start": read(notes_dir / "start.md"),
        "layer": {l: read(notes_dir / f"layer_{l}.md") for l in LAYERS},
        "point": read(notes_dir / "point.md"),
        "legend": {d: read(notes_dir / f"legend_{d}.md") for d in ["shape", "color", "position"]},
    }
    template, count = re.subn(r"/\*NOTES\*/.*?/\*END NOTES\*/", lambda _: "/*NOTES*/" + json.dumps(notes) + "/*END NOTES*/", template, flags=re.S)
    assert count == 1, "notes marker missing from template"
    used = [k for k, v in notes.items() if v and not isinstance(v, dict)]
    used += [f"{k}_{s}" for k, v in notes.items() if isinstance(v, dict) for s, x in v.items() if x]
    return template, filled, used


def main():
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "demo.html"
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "outputs" / "preview_demo.html"
    page = source.read_text(encoding="utf-8")
    payload, _ = json.JSONDecoder().raw_decode(page, page.index("const D = ") + len("const D = "))
    template = (Path(__file__).parent / "demo_template.html").read_text(encoding="utf-8")
    template, filled, notes = fill(template)
    assert template.count("/*DATA*/null") == 1
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(template.replace("/*DATA*/null", json.dumps(payload, separators=(",", ":"))), encoding="utf-8")
    print(f"wrote {target} ({target.stat().st_size / 1e6:.1f} MB)")
    print("sections filled:", ", ".join(filled) or "none")
    print("notes filled:", ", ".join(notes) or "none")


if __name__ == "__main__":
    main()
