"""Step 5: compare representations and arrangements; writes tables to results/ and figures to assets/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import REPRESENTATIONS, ROOT, THUMB_DIR
from grid_generator import ARRANGEMENTS, positions, render
from visual_analysis import metadata, neighbours

RESULTS, ASSETS = ROOT / "results", ROOT / "assets"


def top_k(name, k, exclude=True):
    return np.array([neighbours(i, name, k, exclude)[0] for i in range(len(metadata()))])


def adjacency(pos, labels):
    """Share of side-by-side or stacked tile pairs that carry the same label."""
    grid = np.full(pos.max(0) + 1, -1)
    grid[pos[:, 0], pos[:, 1]] = labels
    same = total = 0
    for a, b in ((grid[:, :-1], grid[:, 1:]), (grid[:-1], grid[1:])):
        valid = (a >= 0) & (b >= 0)
        same += ((a == b) & valid).sum()
        total += valid.sum()
    return same / total


def figure_one_query(category, k=5):
    """One clip and its neighbours under each representation."""
    meta = metadata()
    scores = {i: sum(meta.category[neighbours(i, "yamnet", k)[0]] == category)
              - sum(meta.category[neighbours(i, "resnet18", k)[0]] == category)
              for i in meta.index[meta.category == category]}
    query = max(scores, key=scores.get)  # deliberately the clip where the two networks differ most
    fig, axes = plt.subplots(len(REPRESENTATIONS), k + 1, figsize=(11, 8))
    for row, name in zip(axes, REPRESENTATIONS):
        for n, (ax, i) in enumerate(zip(row, [query, *neighbours(query, name, k)[0]])):
            ax.imshow(plt.imread(THUMB_DIR / f"{meta.item_id[i]}.png"))
            ax.set_title(("QUERY: " if n == 0 else "") + meta.category[i], fontsize=9,
                         color="black" if n == 0 else ("green" if meta.category[i] == category else "red"))
            ax.set_xticks([])
            ax.set_yticks([])
        row[0].set_ylabel(name, fontsize=11)
    fig.suptitle(f"Neighbours of {meta.item_id[query]} under four representations")
    plt.tight_layout()
    plt.savefig(ASSETS / "one_query.png", dpi=150)
    plt.close()


def main():
    RESULTS.mkdir(exist_ok=True)
    ASSETS.mkdir(exist_ok=True)
    meta = metadata()
    cat, group, src = meta.target.to_numpy(), meta.group.factorize()[0], meta.src_file.to_numpy()
    has_sibling = meta.src_file.map(meta.src_file.value_counts()).to_numpy() > 1
    silent, loud = meta.silent_fraction.to_numpy(), meta.rms_db.to_numpy()

    nn = {name: top_k(name, 10) for name in REPRESENTATIONS}
    retrieval, leak, per_cat, layout = [], [], {}, []
    for name in REPRESENTATIONS:
        t = nn[name]
        hit = cat[t] == cat[:, None]
        retrieval.append(dict(representation=name, p1=hit[:, 0].mean(), p5=hit[:, :5].mean(), p10=hit.mean(),
                              group_p5=(group[t[:, :5]] == group[:, None]).mean(),
                              silence_gap=np.abs(silent[t[:, :5]] - silent[:, None]).mean(),
                              loudness_gap_db=np.abs(loud[t[:, :5]] - loud[:, None]).mean()))
        raw = top_k(name, 1, exclude=False)[:, 0]
        leak.append(dict(representation=name, p1_excluding_same_source=hit[:, 0].mean(),
                         p1_including_same_source=(cat[raw] == cat).mean(),
                         sibling_is_top1=(src[raw] == src)[has_sibling].mean()))
        per_cat[name] = pd.Series(hit[:, :5].mean(1)).groupby(meta.category).mean()
        for arr in ARRANGEMENTS:
            pos = positions(arr, name)
            layout.append(dict(representation=name, arrangement=arr,
                               same_category=adjacency(pos, cat), same_group=adjacency(pos, group)))
            if name == "yamnet" or arr == "map":
                render(pos).resize((840, 1050)).save(ASSETS / f"grid_{arr}_{name}.png")

    pd.DataFrame(retrieval).to_csv(RESULTS / "retrieval.csv", index=False)
    pd.DataFrame(leak).to_csv(RESULTS / "same_source.csv", index=False)
    pd.DataFrame(layout).to_csv(RESULTS / "layouts.csv", index=False)
    per_cat = pd.DataFrame(per_cat)
    per_cat.to_csv(RESULTS / "per_category_p5.csv")

    pairs = pd.crosstab(np.repeat(meta.category.to_numpy(), 5), meta.category.to_numpy()[nn["yamnet"][:, :5].ravel()])
    pairs = pairs.stack()
    pairs = pairs[pairs.index.get_level_values(0) != pairs.index.get_level_values(1)]
    pairs.sort_values(ascending=False).head(15).rename("neighbour_count").rename_axis(
        ["query", "retrieved"]).to_csv(RESULTS / "confusions_yamnet.csv")

    overlap = pd.DataFrame(index=list(REPRESENTATIONS), columns=list(REPRESENTATIONS), dtype=float)
    for a in REPRESENTATIONS:
        for b in REPRESENTATIONS:
            overlap.loc[a, b] = np.mean([len(set(x) & set(y)) / 10 for x, y in zip(nn[a], nn[b])])
    overlap.to_csv(RESULTS / "neighbour_overlap.csv")

    odd = meta[["item_id", "category", "silent_fraction"]].copy()
    odd["group_matches"] = (group[nn["yamnet"]] == group[:, None]).sum(1)
    odd["nearest_category"] = meta.category.to_numpy()[nn["yamnet"][:, 0]]
    odd[odd.group_matches == 0].to_csv(RESULTS / "outliers_yamnet.csv", index=False)

    # what do the two axes of the YAMNet map track, and what would chance look like?
    pos = positions("map", "yamnet")
    rng = np.random.default_rng(0)
    rand = rng.integers(0, len(meta), (len(meta), 5))
    pd.DataFrame([dict(
        corr_column_vs_silent_share=np.corrcoef(pos[:, 1], silent)[0, 1],
        corr_column_vs_loudness=np.corrcoef(pos[:, 1], loud)[0, 1],
        corr_row_vs_silent_share=np.corrcoef(pos[:, 0], silent)[0, 1],
        random_silence_gap=np.abs(silent[rand] - silent[:, None]).mean(),
        random_loudness_gap_db=np.abs(loud[rand] - loud[:, None]).mean(),
        chance_category=39 / 1999, chance_group=399 / 1999,
    )]).to_csv(RESULTS / "map_and_baselines.csv", index=False)
    figure_one_query("laughing")

    ax = per_cat.sort_values("yamnet").plot.barh(figsize=(8, 13), width=0.8)
    ax.set_xlabel("precision@5 (same category, other recordings only)")
    ax.set_ylabel("")
    ax.legend([REPRESENTATIONS[c] for c in per_cat.columns], fontsize=8, loc="lower right")
    plt.tight_layout()
    plt.savefig(ASSETS / "per_category.png", dpi=150)
    plt.close()

    for f in sorted(RESULTS.glob("*.csv")):
        if f.name != "per_category_p5.csv":
            print(f"\n== {f.name}\n{pd.read_csv(f).head(20).round(3).to_string(index=False)}")
    print("\n", per_cat.sort_values("yamnet").round(2).to_string())
    print("outliers:", (odd.group_matches == 0).sum())


if __name__ == "__main__":
    main()
