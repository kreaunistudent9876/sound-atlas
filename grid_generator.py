"""Step 4: arrange clips in a grid and draw it.

    python grid_generator.py --arrangement map --features yamnet --out grid.png
"""
import argparse
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from sklearn.manifold import TSNE

from common import FEATURE_DIR, GROUP_COLOURS, GROUPS, REPRESENTATIONS, THUMB_DIR
from visual_analysis import features, index_of, metadata, neighbours, similarity

ARRANGEMENTS = {
    "original": "Original (file order)",
    "random": "Random (seed 42)",
    "chain": "Similarity chain",
    "map": "Similarity map (t-SNE)",
}
CELL, GAP = 40, 2


def chain_order(sim):
    """Greedy walk: start at the most typical clip, always step to the closest unvisited one."""
    current = int(sim.sum(1).argmax())
    order, free = [current], np.ones(len(sim), bool)
    free[current] = False
    while free.any():
        current = int(np.where(free, sim[current], -np.inf).argmax())
        order.append(current)
        free[current] = False
    return np.array(order)


def map_cells(x, cols):
    """t-SNE to 2-D, then give every clip its own grid cell, as close as possible to its t-SNE point."""
    xy = TSNE(n_components=2, perplexity=30, init="pca", random_state=42, metric="cosine").fit_transform(x) \
        if x.shape[0] > 100 else x[:, :2]
    xy = (xy - xy.min(0)) / (xy.max(0) - xy.min(0))
    rows = int(np.ceil(len(x) / cols))
    cells = np.array([(c / (cols - 1), r / (rows - 1)) for r in range(rows) for c in range(cols)])
    cost = ((xy[:, None] - cells[None]) ** 2).sum(-1)
    _, assigned = linear_sum_assignment(cost)
    return np.stack([assigned // cols, assigned % cols], axis=1)


@lru_cache(maxsize=None)
def positions(arrangement, name, cols=40):
    """(row, column) of every clip, indexed like metadata."""
    n = len(metadata())
    if arrangement == "map":
        cache = FEATURE_DIR / f"map_{name}_{cols}.npy"
        if not cache.exists():
            np.save(cache, map_cells(features(name), cols))
        return np.load(cache)
    if arrangement == "original":
        order = np.arange(n)
    elif arrangement == "random":
        order = np.random.default_rng(42).permutation(n)
    elif arrangement == "chain":
        order = chain_order(similarity(name))
    else:
        raise ValueError(arrangement)
    slot = np.empty(n, int)
    slot[order] = np.arange(n)
    row, col = slot // cols, slot % cols
    if arrangement == "chain":  # snake layout keeps consecutive clips adjacent
        col = np.where(row % 2 == 1, cols - 1 - col, col)
    return np.stack([row, col], axis=1)


@lru_cache(maxsize=None)
def tile(index):
    meta = metadata()
    img = Image.open(THUMB_DIR / f"{meta.item_id[index]}.png").convert("RGB").resize((CELL, CELL))
    colour = GROUP_COLOURS[GROUPS.index(meta.group[index])]
    ImageDraw.Draw(img).rectangle([0, CELL - 5, CELL, CELL], fill=colour)
    return img


def render(pos, selected=None, similar=(), category=None):
    """Draw the grid. Selected clip gets a white box, neighbours cyan boxes with their rank."""
    meta = metadata()
    step = CELL + GAP
    rows, cols = pos.max(0) + 1
    canvas = Image.new("RGB", (int(cols) * step, int(rows) * step), "#111111")
    focus = category and category != "All"
    for i, (r, c) in enumerate(pos):
        img = tile(i)
        if focus and meta.category[i] != category:
            img = img.point(lambda v: v // 5)
        canvas.paste(img, (int(c) * step, int(r) * step))
    draw = ImageDraw.Draw(canvas)

    def box(i, colour, width, label=None):
        x, y = int(pos[i][1]) * step, int(pos[i][0]) * step
        draw.rectangle([x - 1, y - 1, x + CELL, y + CELL], outline=colour, width=width)
        if label:
            draw.rectangle([x, y, x + 15, y + 12], fill=colour)
            draw.text((x + 2, y), label, fill="black")

    for rank, j in enumerate(similar, 1):
        box(j, "#00ffff", 3, str(rank))
    if selected is not None:
        box(selected, "#ffffff", 5)
    return canvas


def item_at(pos, x, y):
    """Which clip was clicked at pixel (x, y) of a rendered grid? None for an empty cell."""
    hit = np.flatnonzero((pos[:, 1] == int(x) // (CELL + GAP)) & (pos[:, 0] == int(y) // (CELL + GAP)))
    return int(hit[0]) if len(hit) else None


def main():
    p = argparse.ArgumentParser(description="Render a grid of spectrograms to a PNG file.")
    p.add_argument("--arrangement", choices=ARRANGEMENTS, default="map")
    p.add_argument("--features", choices=REPRESENTATIONS, default="yamnet")
    p.add_argument("--cols", type=int, default=40)
    p.add_argument("--item", help="highlight this clip and its neighbours")
    p.add_argument("--out", default="grid.png")
    a = p.parse_args()
    selected, similar = None, ()
    if a.item:
        selected = index_of(a.item)
        similar = neighbours(selected, a.features)[0]
    render(positions(a.arrangement, a.features, a.cols), selected, similar).save(a.out)
    print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
