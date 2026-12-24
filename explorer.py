"""Logic shared by the Gradio and Streamlit apps."""
import pandas as pd

from common import AUDIO_DIR, REPRESENTATIONS, THUMB_DIR
from visual_analysis import metadata, neighbours


def categories():
    return ["All"] + sorted(metadata().category.unique())


def label(i):
    m = metadata()
    return f"{m.category[i].replace('_', ' ')} · {m.item_id[i]}"


def audio_path(i):
    path = AUDIO_DIR / metadata().filename[i]
    return str(path) if path.exists() else None


def thumb_path(i):
    return str(THUMB_DIR / f"{metadata().item_id[i]}.png")


def details(i):
    r = metadata().iloc[i]
    return pd.DataFrame(
        [("Item ID", r.item_id), ("Category", r.category), ("Group", r.group), ("Fold", r.fold),
         ("Freesound source", r.src_file), ("Loudness (RMS dBFS)", r.rms_db),
         ("Silent share", f"{r.silent_fraction:.0%}")], columns=["Field", "Value"]).astype(str)


def neighbour_table(i, name, k, exclude_same_source):
    m = metadata()
    top, scores = neighbours(i, name, k, exclude_same_source)
    return top, pd.DataFrame({
        "rank": range(1, len(top) + 1), "item_id": m.item_id[top].values, "category": m.category[top].values,
        "cosine": scores.round(3), "same category": ["yes" if m.category[j] == m.category[i] else "no" for j in top]})


def comparison_table(i, k, exclude_same_source):
    """The category of each neighbour under every representation, side by side."""
    m = metadata()
    cols = {REPRESENTATIONS[n]: [m.category[j] for j in neighbours(i, n, k, exclude_same_source)[0]]
            for n in REPRESENTATIONS}
    return pd.DataFrame({"rank": range(1, k + 1), **cols})
