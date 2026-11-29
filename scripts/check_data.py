"""Data audit (report Section 2): counts, image sizes, broken files, duplicates,
colour statistics and a sample grid. Writes everything to results/data_check/.

Run:  python scripts/check_data.py
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from src.config import CLASS_LABELS, CLASS_NAMES, DATASET_DIR, RESULTS_DIR
from src.utils import save_json

OUT = RESULTS_DIR / "data_check"
OUT.mkdir(parents=True, exist_ok=True)

FRESHNESS_MAP = {"highly fresh": "highly_fresh", "fresh": "fresh", "not fresh": "not_fresh"}


def dhash(img, size=8):
    """64-bit difference hash: robust to small resizes/re-encoding, used to find near-duplicates."""
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def main():
    rows = []
    for folder in sorted(DATASET_DIR.iterdir()):
        if not folder.is_dir():
            continue
        species_raw, fresh_raw = [s.strip() for s in folder.name.split(" - ")]
        species = species_raw.capitalize()  # "Chanos Chanos" -> "Chanos chanos"
        freshness = FRESHNESS_MAP[" ".join(fresh_raw.lower().split())]
        for f in sorted(folder.iterdir()):
            rel = f.relative_to(ROOT).as_posix()
            row = {"filepath": rel, "species": species, "freshness": freshness, "label": CLASS_NAMES.index(freshness), "broken": False}
            try:
                data = f.read_bytes()
                row["md5"] = hashlib.md5(data).hexdigest()
                with Image.open(f) as im:
                    im.load()
                    row["mode"] = im.mode
                    row["width"], row["height"] = im.size
                    rgb = im.convert("RGB")
                a = np.asarray(rgb, dtype=np.float32) / 255.0
                row["mean_r"], row["mean_g"], row["mean_b"] = a.reshape(-1, 3).mean(0)
                row["brightness"] = a.mean()
                hsv = np.asarray(rgb.convert("HSV"), dtype=np.float32) / 255.0
                row["saturation"] = hsv[..., 1].mean()
                row["dhash"] = dhash(rgb)
            except Exception as e:  # corrupt / unreadable file
                row["broken"] = True
                row["error"] = str(e)
            rows.append(row)
    inv = pd.DataFrame(rows)
    inv.to_csv(OUT / "image_inventory.csv", index=False)
    ok = inv[~inv.broken].copy()

    # ---- counts
    counts = inv.pivot_table(index="species", columns="freshness", values="filepath",  aggfunc="count", fill_value=0)[CLASS_NAMES]
    counts["total"] = counts.sum(1)
    counts.loc["TOTAL"] = counts.sum()
    counts.to_csv(OUT / "class_counts.csv")
    print(counts)

    fig, ax = plt.subplots(figsize=(11, 4.5))
    c = counts.drop("TOTAL")[CLASS_NAMES]
    x = np.arange(len(c))
    for k, (cls, lab) in enumerate(zip(CLASS_NAMES, CLASS_LABELS)):
        ax.bar(x + (k - 1) * 0.27, c[cls], 0.27, label=lab)
    ax.set_xticks(x, [s.replace(" ", "\n") for s in c.index], fontsize=8)
    ax.set_ylabel("images")
    ax.set_title("Images per species and freshness level")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "class_counts.png", dpi=130)
    plt.close(fig)

    # ---- sizes
    size_stats = ok[["width", "height"]].describe().round(1)
    size_stats.to_csv(OUT / "image_size_stats.csv")
    ok["aspect"] = ok.width / ok.height
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].scatter(ok.width, ok.height, s=4, alpha=0.4)
    ax[0].set_xlabel("width (px)")
    ax[0].set_ylabel("height (px)")
    ax[0].set_title("Original image sizes")
    ax[1].hist(ok.aspect, bins=40)
    ax[1].set_title("Aspect ratio (width / height)")
    fig.tight_layout()
    fig.savefig(OUT / "image_sizes.png", dpi=130)
    plt.close(fig)

    # ---- exact duplicates (identical bytes)
    dup = ok[ok.duplicated("md5", keep=False)].sort_values("md5")
    dup.to_csv(OUT / "duplicates_exact.csv", index=False)
    groups = dup.groupby("md5")
    cross_label = sum(g.freshness.nunique() > 1 for _, g in groups)
    cross_species = sum(g.species.nunique() > 1 for _, g in groups)

    # ---- near duplicates (dHash Hamming distance)
    h = ok.dhash.astype(np.uint64).values
    near = []
    for i in range(len(h)):
        x = np.bitwise_xor(h[i], h[i + 1:])
        d = np.array([bin(int(v)).count("1") for v in x]) if len(x) else np.array([])
        for j in np.where(d <= 6)[0]:
            near.append((i, i + 1 + j, int(d[j])))
    near_df = pd.DataFrame(near, columns=["i", "j", "hamming"])
    if len(near_df):
        near_df["file_i"] = ok.filepath.values[near_df.i]
        near_df["file_j"] = ok.filepath.values[near_df.j]
        near_df["same_class"] = (ok.species.values[near_df.i] == ok.species.values[near_df.j]) & (
            ok.freshness.values[near_df.i] == ok.freshness.values[near_df.j])
        near_df["md5_equal"] = ok.md5.values[near_df.i] == ok.md5.values[near_df.j]
    near_df.to_csv(OUT / "near_duplicates.csv", index=False)
    near_counts = {f"hamming<={t}": int((near_df.hamming <= t).sum()) if len(near_df) else 0 for t in (0, 2, 4, 6)}

    # Visual check of near-duplicate pairs that are NOT byte-identical.
    show = near_df[~near_df.md5_equal].sort_values("hamming").head(8) if len(near_df) else near_df
    if len(show):
        fig, ax = plt.subplots(2, len(show), figsize=(len(show) * 1.8, 4))
        ax = np.atleast_2d(ax)
        for k, (_, r) in enumerate(show.iterrows()):
            for a, f in zip(ax[:, k], (r.file_i, r.file_j)):
                a.imshow(Image.open(ROOT / f).convert("RGB"))
                a.axis("off")
                a.set_title(Path(f).parent.name[:22] + f"\n{Path(f).name[:14]}", fontsize=6)
            ax[1, k].set_xlabel(f"d={r.hamming}")
        fig.suptitle("Closest non-identical image pairs (dHash distance)")
        fig.tight_layout()
        fig.savefig(OUT / "near_duplicate_examples.png", dpi=120)
        plt.close(fig)

    # ---- colour statistics per freshness level
    fig, ax = plt.subplots(1, 5, figsize=(17, 3.6))
    for a, col in zip(ax, ["brightness", "saturation", "mean_r", "mean_g", "mean_b"]):
        a.boxplot([ok[ok.freshness == c][col] for c in CLASS_NAMES], showfliers=False)
        a.set_xticks([1, 2, 3], CLASS_LABELS, fontsize=8)
        a.set_title(col)
    fig.suptitle("Simple colour statistics per freshness level (whole image)")
    fig.tight_layout()
    fig.savefig(OUT / "color_by_freshness.png", dpi=130)
    plt.close(fig)
    ok.groupby("freshness")[["brightness", "saturation", "mean_r", "mean_g", "mean_b"]].agg(["mean", "std"]).round(4) \
        .to_csv(OUT / "color_by_freshness.csv")

    # ---- sample grid: rows = species, columns = freshness (2 random images each)
    species_list = sorted(ok.species.unique())
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(len(species_list), 6, figsize=(10, len(species_list) * 1.75))
    for i, sp in enumerate(species_list):
        for k, cls in enumerate(CLASS_NAMES):
            files = ok[(ok.species == sp) & (ok.freshness == cls)].filepath.values
            for m, f in enumerate(rng.choice(files, 2, replace=False)):
                a = ax[i, k * 2 + m]
                a.imshow(Image.open(ROOT / f).convert("RGB"))
                a.set_xticks([])
                a.set_yticks([])
                if i == 0 and m == 0:
                    a.set_title(CLASS_LABELS[k], fontsize=9, loc="left")
            ax[i, 0].set_ylabel(sp.replace(" ", "\n"), fontsize=7)
    fig.suptitle("Sample images (rows: species, column pairs: freshness)")
    fig.tight_layout()
    fig.savefig(OUT / "sample_grid.png", dpi=120)
    plt.close(fig)

    summary = {
        "total_files": int(len(inv)),
        "broken_files": int(inv.broken.sum()),
        "non_rgb_modes": inv["mode"].value_counts().to_dict(),
        "num_species": int(ok.species.nunique()),
        "num_classes_24": int(ok.groupby(["species", "freshness"]).ngroups),
        "freshness_counts": ok.freshness.value_counts().reindex(CLASS_NAMES).to_dict(),
        "min_class_count_24": int(counts.drop("TOTAL")[CLASS_NAMES].values.min()),
        "max_class_count_24": int(counts.drop("TOTAL")[CLASS_NAMES].values.max()),
        "width_median": float(ok.width.median()),
        "height_median": float(ok.height.median()),
        "width_range": [int(ok.width.min()), int(ok.width.max())],
        "height_range": [int(ok.height.min()), int(ok.height.max())],
        "aspect_ratio_range": [float(ok.aspect.min()), float(ok.aspect.max())],
        "exact_duplicate_groups": int(groups.ngroups),
        "exact_duplicate_files": int(len(dup)),
        "exact_duplicate_groups_with_conflicting_freshness": int(cross_label),
        "exact_duplicate_groups_across_species": int(cross_species),
        "near_duplicate_pairs": near_counts,
    }
    save_json(summary, OUT / "summary.json")
    print(summary)


if __name__ == "__main__":
    main()
