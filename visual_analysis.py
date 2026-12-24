"""Step 3: load cached outputs, compare items and retrieve neighbours.

    python visual_analysis.py --item 1-100032-A-0 --features yamnet -k 8
"""
import argparse
from functools import lru_cache

import numpy as np
import pandas as pd

from common import FEATURE_DIR, METADATA, REPRESENTATIONS


@lru_cache(maxsize=None)
def metadata():
    return pd.read_csv(METADATA)


def normalise(x, standardise):
    """Centre (optionally z-score) each dimension, then scale rows to unit length."""
    x = x.astype(np.float64) - x.mean(0)
    if standardise:  # handcrafted features mix very different units
        x /= x.std(0) + 1e-9
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


@lru_cache(maxsize=None)
def features(name):
    return normalise(np.load(FEATURE_DIR / f"{name}.npy"), standardise=name in ("mfcc", "hog"))


@lru_cache(maxsize=None)
def similarity(name):
    """Cosine similarity between every pair of clips."""
    x = features(name)
    return x @ x.T


def neighbours(index, name, k=8, exclude_same_source=True):
    """Indices and scores of the k most similar clips.

    Clips cut from the same original recording are skipped by default, because
    matching them says more about the microphone than about the kind of sound.
    """
    scores = similarity(name)[index].copy()
    scores[index] = -np.inf
    if exclude_same_source:
        src = metadata().src_file.to_numpy()
        scores[src == src[index]] = -np.inf
    top = np.argsort(-scores)[:k]
    return top, scores[top]


def index_of(item_id):
    hits = np.flatnonzero(metadata().item_id.to_numpy() == item_id)
    if not len(hits):
        raise SystemExit(f"Unknown item id: {item_id}")
    return int(hits[0])


def main():
    p = argparse.ArgumentParser(description="Find clips that are similar to a given clip.")
    p.add_argument("--item", required=True, help="item id, e.g. 1-100032-A-0")
    p.add_argument("--features", choices=REPRESENTATIONS, default="yamnet")
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--include-same-source", action="store_true")
    a = p.parse_args()
    meta = metadata()
    i = index_of(a.item)
    print(f"Query: {a.item}  [{meta.category[i]}]   using {REPRESENTATIONS[a.features]}")
    for rank, (j, s) in enumerate(zip(*neighbours(i, a.features, a.k, not a.include_same_source)), 1):
        print(f"{rank:2d}. {meta.item_id[j]:18s} {meta.category[j]:18s} cosine={s:.3f}")


if __name__ == "__main__":
    main()
