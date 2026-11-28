"""Build caption_clip.ipynb from dev/notebook_source.py and dev/demo_template.html.

Also writes dev/run_local.py, a plain script of the code cells for testing outside Colab.
Usage: python dev/build_notebook.py
"""
import json
from pathlib import Path

here = Path(__file__).parent
source = (here / "notebook_source.py").read_text(encoding="utf-8")
template = (here / "demo_template.html").read_text(encoding="utf-8")

cells = []
for block in ("\n" + source).split("\n# %%")[1:]:
    head, _, body = block.partition("\n")
    body = body.strip("\n").replace("__TEMPLATE__", template.rstrip("\n"))
    kind = "markdown" if "[markdown]" in head else "code"
    if kind == "markdown":
        body = "\n".join(line[2:] if line.startswith("# ") else line.lstrip("#") for line in body.split("\n"))
    cell = {"cell_type": kind, "id": f"cell-{len(cells)}", "metadata": {}, "source": body.splitlines(keepends=True)}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)

notebook = {
    "cells": cells,
    "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                 "kernelspec": {"name": "python3", "display_name": "Python 3"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
(here.parent / "caption_clip.ipynb").write_text(json.dumps(notebook, indent=1), encoding="utf-8")

parts = []
for cell in cells:
    if cell["cell_type"] != "code":
        continue
    text = "".join(cell["source"])
    if text.startswith("%%writefile "):
        first, _, rest = text.partition("\n")
        text = f"open({first.split()[1]!r}, 'w', encoding='utf-8').write({rest!r})"
    compile(text, "cell", "exec")
    parts.append(text)
(here / "run_local.py").write_text("\n\n".join(parts), encoding="utf-8")
print(f"{len(cells)} cells written; all code cells compile")
