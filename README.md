# Tiny CLIP Demo - MIT 6.7960 Mini-Project

A tiny CLIP-style model, trained from scratch on images of colored shapes, to investigate whether
**captions determine which details organize a model's image representation.**

To test this hypothesis, I trained four models with identical architectures on the same training dataset of 30,000 images.
The models differ in what the captions associated with the images describe; the first describes only the shape of the object,
the second only the object's color, the third only the object's position, and the fourth describes all three features. I also
compared these models with an untrained network. For each of the 5,000 held-out images, I checked whether its nearest neighbors 
share its shape, color and position, after each convolution layer and at the final output.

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
Copyright (c) 2026 Suraj. The notebook downloads it in the session, but it is not stored in this repository. 
The demo embeds and displays 5,000 of its images and restates the full license notice at the bottom.

## Writing

Write in the files under `content/` (sections) and `content/notes/` (side-panel notes), then run
`python dev/rebuild_demo.py`. It builds `outputs/preview_demo.html` from the data in `results/demo.html`.
Each file's first line says where its text appears. Empty files keep the placeholder or show nothing.
