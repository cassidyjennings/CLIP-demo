# CLIP-demo

A tiny CLIP-style model, trained from scratch on colored shapes, to test one claim:
**captions determine which details organize a model's image representation.**

Each model sees the same images with a different kind of caption (shape only, color only, position only, or all three)
and is compared with an untrained network. For every held-out image we check whether its nearest neighbors share its
shape, color and position, after each convolution layer and at the final output.

## Files

| File | What it is |
|---|---|
| `caption_clip.ipynb` | Colab notebook: data, models, contrastive loss, training, scoring, demo export |
| `results/demo.html` | Interactive demo (open in a browser, works offline) |
| `results/results.json` | Scores and nearest neighbors from the 3-seed run |
| `dev/notebook_source.py`, `dev/demo_template.html` | Editable sources; `python dev/build_notebook.py` rebuilds the notebook from them |

## Run

Open the notebook in Colab, choose a T4 GPU, and run all cells. Weights and results are saved to
`MyDrive/caption-clip` in Google Drive.

## Data

`Shapes.Dataset.Fall.2026` from [surajrdy/hw4-dataset](https://github.com/surajrdy/hw4-dataset), MIT License,
Copyright (c) 2026 Suraj. The notebook downloads it; it is not stored in this repository. The demo embeds
5,000 of its images and includes the full license notice.

## Writing

Write in the files under `content/` (sections) and `content/notes/` (side-panel notes), then run
`python dev/rebuild_demo.py`. It builds `outputs/preview_demo.html` from the data in `results/demo.html`.
Each file's first line says where its text appears. Empty files keep the placeholder or show nothing.
