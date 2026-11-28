# %% [markdown]
# # Tiny CLIP: does a model learn what its captions say?
#
# A very small CLIP-style model (image encoder + text encoder + contrastive loss), trained from scratch
# on a dataset of colored shapes. Each model sees the same images with a different kind of caption.
#
# **Claim being tested (a hypothesis):** captions determine which details organize a model's image representation.
#
# **How to run:** Runtime > Change runtime type > GPU, then Runtime > Run all. Colab will ask for Google Drive
# access so that weights and results are saved. Set `QUICK = True` for a fast run that only checks the code works.

# %%
import base64
import hashlib
import io
import json
import os
import urllib.request

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from tqdm.auto import tqdm

QUICK = os.environ.get('CAPTION_CLIP_QUICK') == '1'  # or just set True: tiny run, results are meaningless
RETRAIN = False                 # False: reuse saved weights that were trained with identical settings
SEEDS = [0] if QUICK else [0, 1, 2]   # 3 seeds; use [0] for a faster single run

CONFIG = dict(
    n_train=2_000 if QUICK else 30_000,
    n_test=5_000,
    epochs=3 if QUICK else 10,
    batch_size=256,
    lr=2e-4,
    tau=0.07,
    latent_dim=128,
    word_dim=64,
    midline_margin=0.08,        # drop images whose center is this close to a midline (image width = 1)
    split_seed=0,
)
N_NEIGHBORS = 10
SNAPSHOT_SEED = SEEDS[0]        # this run also records the layer-stack animation

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', device, '| QUICK:', QUICK)

try:
    from google.colab import drive
    drive.mount('/content/drive')
    OUT_DIR = '/content/drive/MyDrive/caption-clip'
except ImportError:
    OUT_DIR = 'outputs'
if QUICK:
    OUT_DIR = os.path.join(OUT_DIR, 'quick')   # never mix quick-test files with real results
os.makedirs(OUT_DIR, exist_ok=True)
print('saving to:', OUT_DIR)

# %% [markdown]
# ## 1. Data
# The class dataset has exact labels for shape, color and center. It has no size label, so size is not used.
# Images with a center close to a midline are dropped, because "top left" would be unclear for them.

# %%
DATA_URL = 'https://github.com/surajrdy/hw4-dataset/releases/download/hw4/Shapes.Dataset.Fall.2026.npy'
DATA_SHA256 = '7ac27887413f31135fb8ccca8ec2d6f42df6a02420a27932aa0aec3907cabcc1'
DATA_PATH = os.environ.get('SHAPES_PATH', 'shapes_dataset.npy')

if not os.path.exists(DATA_PATH):
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)

digest = hashlib.sha256()
with open(DATA_PATH, 'rb') as f:
    for block in iter(lambda: f.read(1 << 20), b''):
        digest.update(block)
# The file is a pickle, which can run code when loaded. Only load the exact file that was inspected.
assert digest.hexdigest() == DATA_SHA256, 'data file differs from the inspected one'
raw = np.load(DATA_PATH, allow_pickle=True).item()

SHAPES = ['circle', 'square', 'triangle']
COLORS = ['teal', 'blue', 'purple', 'pink', 'red', 'orange', 'olive', 'green']   # names chosen from the pixels
POSITIONS = ['top left', 'top right', 'bottom left', 'bottom right']
ATTRIBUTES = {'shape': SHAPES, 'color': COLORS, 'position': POSITIONS}

center = raw['center'].reshape(-1, 2)          # (x, y) in 0..1, y points down
labels_all = np.stack([
    raw['shape_labels'].astype(np.int64),
    raw['color_labels'].astype(np.int64),
    (center[:, 0] > 0.5).astype(np.int64) + 2 * (center[:, 1] > 0.5).astype(np.int64),
], axis=1)

clear = np.flatnonzero((np.abs(center - 0.5) >= CONFIG['midline_margin']).all(axis=1))
order = np.random.default_rng(CONFIG['split_seed']).permutation(clear)
test_ids = order[:CONFIG['n_test']]
train_ids = order[CONFIG['n_test']:CONFIG['n_test'] + CONFIG['n_train']]
assert len(train_ids) == CONFIG['n_train'] and not set(test_ids) & set(train_ids)
print(f'{len(clear)} images with a clear position; train {len(train_ids)}, held out {len(test_ids)}')

def to_tensor(ids):
    return torch.from_numpy(raw['imgs'][ids]).permute(0, 3, 1, 2).contiguous().to(device)   # uint8

train_imgs, test_imgs = to_tensor(train_ids), to_tensor(test_ids)
train_labels = torch.from_numpy(labels_all[train_ids]).to(device)
test_labels = torch.from_numpy(labels_all[test_ids]).to(device)

def normalize_pixels(batch):
    return batch.float().div(255).sub(0.5).div(0.5)

# %%
# Check by eye: each title must describe its picture.
import matplotlib.pyplot as plt

fig, axes = plt.subplots(4, 8, figsize=(14, 8))
for i, ax in enumerate(axes.flat):
    s, c, p = labels_all[test_ids[i]]
    ax.imshow(raw['imgs'][test_ids[i]])
    ax.set_title(f'{COLORS[c]} {SHAPES[s]}\n{POSITIONS[p]}', fontsize=9)
    ax.axis('off')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'sample_grid.png'), dpi=100)
plt.show()

# %% [markdown]
# ## 2. Captions and models

# %%
CAPTION_TYPES = ['shape', 'color', 'position', 'all']

def make_caption(kind, s, c, p):
    shape, color, position = SHAPES[s], COLORS[c], POSITIONS[p]
    article = lambda word: 'an' if word[0] in 'aeiou' else 'a'
    if kind == 'shape':
        return f'a {shape}'
    if kind == 'color':
        return f'{article(color)} {color} object'
    if kind == 'position':
        return f'an object in the {position}'
    return f'{article(color)} {color} {shape} in the {position}'

every_combination = [(s, c, p) for s in range(3) for c in range(8) for p in range(4)]
VOCAB = ['<pad>'] + sorted({w for k in CAPTION_TYPES for combo in every_combination
                            for w in make_caption(k, *combo).split()})
WORD_ID = {w: i for i, w in enumerate(VOCAB)}

def encode_captions(kind, labels):
    """Return (token table of the distinct captions, caption number of every image)."""
    texts = [make_caption(kind, *row) for row in labels.tolist()]
    distinct = sorted(set(texts))
    length = max(len(t.split()) for t in distinct)
    tokens = torch.zeros(len(distinct), length, dtype=torch.long)
    for i, text in enumerate(distinct):
        ids = [WORD_ID[w] for w in text.split()]
        tokens[i, :len(ids)] = torch.tensor(ids)
    number = {t: i for i, t in enumerate(distinct)}
    return tokens.to(device), torch.tensor([number[t] for t in texts], device=device)

for kind in CAPTION_TYPES:
    print(f"{kind:9s} {len(encode_captions(kind, train_labels)[0]):3d} distinct captions, e.g. "
          f"'{make_caption(kind, *train_labels[0].tolist())}'")

class ImageEncoder(nn.Module):
    """4 strided convolutions, then one linear layer. No averaging over the image, so position is kept."""

    def __init__(self, latent_dim):
        super().__init__()
        widths = [3, 32, 64, 128, 256]                      # image size: 64 -> 32 -> 16 -> 8 -> 4
        self.convs = nn.ModuleList(
            nn.Conv2d(a, b, 4, stride=2, padding=1) for a, b in zip(widths, widths[1:]))
        self.fc = nn.Linear(256 * 4 * 4, latent_dim)

    def forward(self, x, return_layers=False):
        layers = {}
        for i, conv in enumerate(self.convs, 1):
            x = F.relu(conv(x))
            if return_layers:
                layers[f'conv{i}'] = F.adaptive_avg_pool2d(x, 4).flatten(1)   # pool to a 4x4 grid
        out = F.normalize(self.fc(x.flatten(1)), dim=1)
        if return_layers:
            layers['output'] = out
            return layers
        return out

class TextEncoder(nn.Module):
    """Average the word embeddings, then a small MLP. Word order is ignored."""

    def __init__(self, vocab_size, word_dim, latent_dim):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, word_dim, padding_idx=0)
        self.mlp = nn.Sequential(nn.Linear(word_dim, latent_dim), nn.ReLU(), nn.Linear(latent_dim, latent_dim))

    def forward(self, tokens):
        mask = (tokens != 0).unsqueeze(-1)
        mean = (self.embed(tokens) * mask).sum(1) / mask.sum(1)
        return F.normalize(self.mlp(mean), dim=1)

def build_models(seed):
    torch.manual_seed(seed)       # every caption type starts from the same weights
    image_encoder = ImageEncoder(CONFIG['latent_dim'])
    text_encoder = TextEncoder(len(VOCAB), CONFIG['word_dim'], CONFIG['latent_dim'])
    return image_encoder.to(device), text_encoder.to(device)

# %% [markdown]
# ## 3. Contrastive loss
# Standard CLIP has exactly one correct match per row. Here many images share a caption, so every item in
# the batch with an identical caption counts as correct. With $P(i)$ the batch items whose caption equals item $i$'s:
#
# $$\mathcal{L}_i = -\frac{1}{|P(i)|}\sum_{j \in P(i)} \log \frac{\exp(u_i^\top v_j/\tau)}{\sum_k \exp(u_i^\top v_k/\tau)}$$
#
# This is averaged over images, and then with the text-to-image direction. The lowest value it can reach is the
# average of $\log |P(i)|$ (printed as `floor`), so it does not go to zero.

# %%
def caption_contrastive_loss(u, v, caption_ids, tau):
    logits = u @ v.T / tau   # [B x B]
    positive = (caption_ids[:, None] == caption_ids[None, :]).float()   # [B x B], symmetric
    count = positive.sum(1)
    image_to_text = -(positive * logits.log_softmax(1)).sum(1) / count
    text_to_image = -(positive * logits.T.log_softmax(1)).sum(1) / count
    return (image_to_text.mean() + text_to_image.mean()) / 2

# Check: when all captions differ, this must equal ordinary cross-entropy (the standard CLIP loss) in both directions.
_u, _v = (F.normalize(torch.randn(6, 8), dim=1) for _ in range(2))
_t = torch.arange(6)
_expected = (F.cross_entropy(_u @ _v.T / 0.07, _t) + F.cross_entropy(_v @ _u.T / 0.07, _t)) / 2
assert torch.isclose(caption_contrastive_loss(_u, _v, _t, 0.07), _expected)
print('loss check passed')

# %% [markdown]
# ## 4. Training

# %%
def train(kind, seed):
    path = os.path.join(OUT_DIR, f'weights_{kind}_seed{seed}.pt')
    record = seed == SNAPSHOT_SEED
    have_snapshots = os.path.exists(snapshot_path(kind)) and json.load(open(snapshot_path(kind)))['config'] == CONFIG
    image_encoder, text_encoder = build_models(seed)
    if not RETRAIN and os.path.exists(path) and (have_snapshots or not record):
        saved = torch.load(path, map_location=device)
        if saved['config'] == CONFIG:
            image_encoder.load_state_dict(saved['image'])
            text_encoder.load_state_dict(saved['text'])
            print(f'{kind}, seed {seed}: loaded saved weights')
            return image_encoder

    tokens, caption_of = encode_captions(kind, train_labels)
    optimizer = torch.optim.Adam([*image_encoder.parameters(), *text_encoder.parameters()], lr=CONFIG['lr'])
    shuffler = torch.Generator().manual_seed(seed)     # same batch order for every caption type
    batch_size = CONFIG['batch_size']
    steps = CONFIG['epochs'] * (len(train_imgs) // batch_size)
    progress = tqdm(total=steps, desc=f'train {kind}, seed {seed}', unit='batch')
    history = dict(config=CONFIG, loss=[None], floor=[None], snapshots=[snapshot(image_encoder)] if record else [])
    for epoch in range(CONFIG['epochs']):
        permutation = torch.randperm(len(train_imgs), generator=shuffler).to(device)
        losses, floors = [], []
        for start in range(0, len(permutation) - batch_size + 1, batch_size):
            batch = permutation[start:start + batch_size]
            ids = caption_of[batch]
            u = image_encoder(normalize_pixels(train_imgs[batch]))
            v = text_encoder(tokens)[ids]
            loss = caption_contrastive_loss(u, v, ids, CONFIG['tau'])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.detach())
            progress.update()
            floors.append((ids[:, None] == ids[None, :]).sum(1).float().log().mean())
        tqdm.write(f'{kind}, seed {seed}, epoch {epoch:2d}: loss {torch.stack(losses).mean():.4f} '
                   f'(floor {torch.stack(floors).mean():.4f})')
        history['loss'].append(torch.stack(losses).mean().item())
        history['floor'].append(torch.stack(floors).mean().item())
        if record:
            history['snapshots'].append(snapshot(image_encoder))
    progress.close()
    if record:
        with open(snapshot_path(kind), 'w') as f:
            json.dump(history, f)
    torch.save(dict(config=CONFIG, image=image_encoder.state_dict(), text=text_encoder.state_dict()), path)
    return image_encoder

# %% [markdown]
# ## 5. Scoring
# For every held-out image, find its 10 nearest neighbors (cosine similarity, itself excluded) and count the
# fraction sharing each detail. The scaled score is (score - chance) / (1 - chance): **0 is chance, 1 is perfect.**

# %%
LAYERS = ['conv1', 'conv2', 'conv3', 'conv4', 'output']
CHANCE = {name: 1 / len(values) for name, values in ATTRIBUTES.items()}

@torch.no_grad()
def layer_features(image_encoder):
    image_encoder.eval()
    chunks = [image_encoder(normalize_pixels(test_imgs[i:i + 500]), return_layers=True)
              for i in range(0, len(test_imgs), 500)]
    return {layer: torch.cat([c[layer] for c in chunks]) for layer in LAYERS}

@torch.no_grad()
def nearest_neighbors(features):
    f = F.normalize(features, dim=1)
    rows = []
    for start in range(0, len(f), 1000):
        similarity = f[start:start + 1000] @ f.T
        row = torch.arange(len(similarity), device=f.device)
        similarity[row, start + row] = -float('inf')      # an image is not its own neighbor
        rows.append(similarity.topk(N_NEIGHBORS, dim=1).indices)
    return torch.cat(rows)

def score(neighbors):
    result = {}
    for column, name in enumerate(ATTRIBUTES):
        values = test_labels[:, column]
        shared = (values[neighbors] == values[:, None]).float().mean().item()
        result[name] = (shared - CHANCE[name]) / (1 - CHANCE[name])
    return result

def choose_stack_sample():
    """48 held-out images: every shape-color pair twice, 12 in each quarter, so no detail predicts another."""
    labels = test_labels.cpu().numpy()
    chosen = []
    for s in range(3):
        for c in range(8):
            for k in range(2):
                q = (2 * c + k + s) % 4
                matches = np.flatnonzero((labels[:, 0] == s) & (labels[:, 1] == c) & (labels[:, 2] == q))
                chosen.append(int(next(i for i in matches if i not in chosen)))
    return chosen

STACK_SAMPLE = choose_stack_sample()

def snapshot_path(kind):
    return os.path.join(OUT_DIR, f'snapshots_{kind}_seed{SNAPSHOT_SEED}.json')

@torch.no_grad()
def snapshot(image_encoder):
    """Per layer: 2D PCA map of the 48 sample images, their neighbors (among the 48 and among all
    held-out images), and the scores on all held-out images."""
    features = layer_features(image_encoder)
    image_encoder.train()
    sample = torch.tensor(STACK_SAMPLE, device=device)
    result = {}
    for layer in LAYERS:
        neighbors = nearest_neighbors(features[layer])
        f = F.normalize(features[layer][sample], dim=1)
        similarity = f @ f.T
        similarity.fill_diagonal_(-float('inf'))
        centered = f - f.mean(0)
        _, _, directions = torch.linalg.svd(centered, full_matrices=False)
        result[layer] = dict(
            coords=(centered @ directions[:2].T).cpu().tolist(),
            local=similarity.topk(N_NEIGHBORS, dim=1).indices.cpu().tolist(),
            neighbors=neighbors[sample].cpu().tolist(),
            scores=score(neighbors),
        )
    return result

all_scores = {}

def evaluate(model_name, seed, image_encoder):
    features = layer_features(image_encoder)
    for layer in tqdm(LAYERS, desc=f'score {model_name}, seed {seed}', unit='layer'):
        neighbors = nearest_neighbors(features[layer])
        all_scores.setdefault(model_name, {}).setdefault(layer, {})[seed] = score(neighbors)

def mean_score(model_name, layer, attribute):
    return float(np.mean([s[attribute] for s in all_scores[model_name][layer].values()]))

# %% [markdown]
# ## 6. First test: shape captions against color captions
# The shape-only model should score clearly higher on shape than the color-only model, and the reverse for color.
# A gap of about 0.2 is the bar. This is a check that the pipeline works: with only 3 or 8 distinct captions,
# a gap at the final output is expected, so on its own it is weak evidence for the claim.

# %%
for kind in ['shape', 'color']:
    for seed in SEEDS:
        evaluate(kind, seed, train(kind, seed))

shape_gap = mean_score('shape', 'output', 'shape') - mean_score('color', 'output', 'shape')
color_gap = mean_score('color', 'output', 'color') - mean_score('shape', 'output', 'color')
print(f'shape score gap (shape model - color model): {shape_gap:+.3f}')
print(f'color score gap (color model - shape model): {color_gap:+.3f}')
if min(shape_gap, color_gap) < 0.2:
    message = 'First test did NOT pass (gap under 0.2). Check for bugs; do not tune until it looks right.'
    if QUICK:
        print(message, '(Expected in a QUICK run.)')
    else:
        raise RuntimeError(message)
else:
    print('First test passed.')

# %% [markdown]
# ## 7. Remaining models and the untrained comparison

# %%
for kind in ['position', 'all']:
    for seed in SEEDS:
        evaluate(kind, seed, train(kind, seed))
for seed in SEEDS:
    evaluate('untrained', seed, build_models(seed)[0])

MODELS = [*CAPTION_TYPES, 'untrained']
for layer in LAYERS:
    print(f"\n{layer}: scaled score (0 = chance, 1 = perfect)")
    print(f"{'trained on':12s}" + ''.join(f'{a:>10s}' for a in ATTRIBUTES))
    for m in MODELS:
        print(f'{m:12s}' + ''.join(f'{mean_score(m, layer, a):10.3f}' for a in ATTRIBUTES))

with open(os.path.join(OUT_DIR, 'results.json'), 'w') as f:
    json.dump(dict(config=CONFIG, seeds=SEEDS, scores=all_scores), f)

# %% [markdown]
# ## 8. Build the demo (one offline HTML file)
# The next cell writes the page template. The cell after it puts the results and images inside.

# %%
%%writefile demo_template.html
__TEMPLATE__

# %%
def align_stack(snapshots):
    """PCA axes can flip or rotate between runs of PCA. Rotate each map to line up with the previous
    epoch (or, at epoch 0, the previous layer), so points only move when the representation changes."""
    def unit(x):
        x = np.asarray(x, dtype=np.float64)
        x = x - x.mean(0)
        return x / (np.sqrt((x ** 2).sum(1).mean()) + 1e-12)
    def rotate_onto(x, target):
        u, _, vt = np.linalg.svd(x.T @ target)
        return x @ u @ vt
    aligned = []
    for e, snap in enumerate(snapshots):
        row = []
        for l, layer in enumerate(LAYERS):
            x = unit(snap[layer]['coords'])
            target = aligned[e - 1][l] if e > 0 else (row[l - 1] if l > 0 else None)
            row.append(x if target is None else rotate_onto(x, target))
        aligned.append(row)
    return [[np.round(m, 3).tolist() for m in row] for row in aligned]

def build_demo(results_path, template_path, out_path):
    """Rebuild the demo from saved results; no training needed."""
    with open(results_path) as f:
        results = json.load(f)
    # All held-out images packed into one picture, because any of them can appear as a neighbor.
    columns = 100
    rows = int(np.ceil(len(test_ids) / columns))
    atlas = np.zeros((rows * 64, columns * 64, 3), dtype=np.uint8)
    for i, image_id in enumerate(test_ids):
        r, c = divmod(i, columns)
        atlas[r * 64:(r + 1) * 64, c * 64:(c + 1) * 64] = raw['imgs'][image_id]
    buffer = io.BytesIO()
    Image.fromarray(atlas).save(buffer, format='PNG', optimize=True)

    stack = dict(sample=STACK_SAMPLE, seed=SNAPSHOT_SEED, models={})
    for kind in CAPTION_TYPES:
        with open(snapshot_path(kind)) as f:
            history = json.load(f)
        snaps = history['snapshots']
        stack['models'][kind] = dict(
            loss=history['loss'], floor=history['floor'], coords=align_stack(snaps),
            local=[[s[l]['local'] for l in LAYERS] for s in snaps],
            neighbors=[[s[l]['neighbors'] for l in LAYERS] for s in snaps],
            scores=[[s[l]['scores'] for l in LAYERS] for s in snaps],
        )
    stack['epochs'] = len(snaps)

    seed_keys = [str(s) for s in results['seeds']]
    scores = {m: {layer: {a: [results['scores'][m][layer][s][a] for s in seed_keys] for a in ATTRIBUTES}
                  for layer in LAYERS} for m in results['scores']}
    payload = dict(
        quick=QUICK, config=results['config'], seeds=results['seeds'], layers=LAYERS,
        attributes=ATTRIBUTES, chance=CHANCE, scores=scores,
        labels=labels_all[test_ids].tolist(), atlasColumns=columns, stack=stack,
        atlas='data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode(),
    )
    with open(template_path, encoding='utf-8') as f:
        html = f.read().replace('/*DATA*/null', json.dumps(payload, separators=(',', ':')))
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f'wrote {out_path} ({os.path.getsize(out_path) / 1e6:.1f} MB)')

DEMO_PATH = os.path.join(OUT_DIR, 'demo.html')
build_demo(os.path.join(OUT_DIR, 'results.json'), 'demo_template.html', DEMO_PATH)
