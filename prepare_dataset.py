"""Step 1: build metadata.csv and one spectrogram thumbnail per clip.

Get the audio first:  git clone --depth 1 https://github.com/karolpiczak/ESC-50.git data/ESC-50
"""
import matplotlib
import numpy as np
import pandas as pd
from PIL import Image

from common import DATA_DIR, GROUPS, METADATA, THUMB_DIR, load_audio, log_mel, spectrogram_gray

CMAP = (matplotlib.colormaps["magma"](np.arange(256))[:, :3] * 255).astype(np.uint8)


def main():
    if not (DATA_DIR / "meta" / "esc50.csv").exists():
        raise SystemExit(f"Dataset not found in {DATA_DIR}. See README, 'Get the data'.")
    meta = pd.read_csv(DATA_DIR / "meta" / "esc50.csv")
    THUMB_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in meta.itertuples():
        y = load_audio(r.filename)
        db = log_mel(y)
        item_id = r.filename[:-4]
        Image.fromarray(CMAP[np.asarray(spectrogram_gray(db, 128))]).save(THUMB_DIR / f"{item_id}.png")
        # share of 50 ms frames that are effectively silent (below -60 dBFS)
        frames = y[: len(y) // 2205 * 2205].reshape(-1, 2205)
        frame_db = 20 * np.log10(np.sqrt((frames ** 2).mean(1)) + 1e-10)
        rows.append(dict(
            item_id=item_id, filename=r.filename, category=r.category, target=r.target,
            group=GROUPS[r.target // 10], fold=r.fold, src_file=r.src_file, take=r.take,
            rms_db=round(float(20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-10)), 2),
            silent_fraction=round(float((frame_db < -60).mean()), 3),
        ))
    pd.DataFrame(rows).to_csv(METADATA, index=False)
    print(f"Wrote {len(rows)} rows to {METADATA.name} and thumbnails to {THUMB_DIR}")


if __name__ == "__main__":
    main()
