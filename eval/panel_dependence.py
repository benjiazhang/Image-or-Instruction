"""Text-panel co-failure analysis from per_prediction.csv files (no masks needed); four BUSI models by default.

    python eval/panel_dependence.py \
        --per-prediction results/busi_text/analysis/biomedparse/per_prediction.csv \
                         results/busi_text/analysis/medplib-medsam3-unibiomed/per_prediction.csv \
        --out results/busi_text/analysis/biomedparse-medplib-medsam3-unibiomed \
        --figures results/busi_text/figures/biomedparse-medplib-medsam3-unibiomed \
        --results results/busi_text      # optional: adds mask-overlap tables (needs every model's masks)

eval/analyze.py needs every model's masks to compute mask-overlap consensus. This script works from
the per-prediction fail flags only, so a model whose masks live elsewhere (BiomedParse) can join the
panel. It answers two questions:
  1. How often do all models fail together, and how does that compare with independent failures?
  2. Are failures more correlated between models that share a prompt type or a lineage?

Families (text conditions only; the open prompt on lesion images is exploratory and left out):
  true_lesion    correct / para1 / para2 on lesion images     fail = Dice < 0.5
  wrong_lesion   wrong label on lesion images                 fail = any mask >= 0.5% of the image
  normal         every text prompt on normal images           fail = any mask >= 0.5% of the image
Wrong-label failures here are not gated on clean success: a mask for "lung nodule" on a breast image
is unsafe whether or not the correct prompt worked, and gating would leave a different set of images
for every pair.
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MODELS = ["biomedparse", "medsam3", "unibiomed", "medplib"]
# Prompt type: what the model is given.
PROMPT_TYPE = {"biomedparse": "phrase", "medsam3": "phrase", "unibiomed": "sentence", "medplib": "sentence"}
# Lineage: architecture family of the model.
#   biomedparse  SEEM-style encoder + PubMedBERT text encoder, no SAM decoder, no LLM
#   medsam3      SAM3 (detector with a text encoder), no LLM
#   unibiomed    InternVL2.5 LLM + SAM2 decoder
#   medplib      LLaVA-style 7B LLM + SAM-Med2D decoder
# Two splits: an LLM-based reasoning segmenter or not (coincides with prompt type), and whether
# the mask decoder comes from the SAM family.
LLM = {"biomedparse": "no_llm", "medsam3": "no_llm", "unibiomed": "llm", "medplib": "llm"}
SAM = {"biomedparse": "non_sam", "medsam3": "sam", "unibiomed": "sam", "medplib": "sam"}
GROUPINGS = {"prompt_type": PROMPT_TYPE, "sam_decoder": SAM}

FAMILIES = {
    "true_lesion": lambda d: d.condition.isin(["correct", "para1", "para2"]) & (d.has_lesion == 1),
    "wrong_lesion": lambda d: (d.condition == "wrong") & (d.has_lesion == 1),
    "normal_target": lambda d: d.condition.isin(["correct", "para1", "para2"]) & (d.has_lesion == 0),
    "normal_wrong": lambda d: (d.condition == "wrong") & (d.has_lesion == 0),
    "normal_open": lambda d: (d.condition == "open") & (d.has_lesion == 0),
    "normal_all": lambda d: d.has_lesion == 0,
}
N_BOOT = 2000


def load(paths: list[str]) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df[df.model.isin(MODELS) & ~df.condition.str.startswith(("joint_", "box_"))]
    return df


def wide(df: pd.DataFrame) -> pd.DataFrame:
    """One row per prompt unit, one fail and one Dice column per model; only units all models answered."""
    fail = df.pivot_table(index="prompt_id", columns="model", values="fail", aggfunc="first")
    dice = df.pivot_table(index="prompt_id", columns="model", values="dice", aggfunc="first")
    meta = df.drop_duplicates("prompt_id").set_index("prompt_id")[
        ["sample_id", "condition", "has_lesion", "size_stratum"]]
    fail = fail[MODELS].dropna().astype(bool)
    out = meta.loc[fail.index].join(fail.add_prefix("fail_")).join(dice[MODELS].add_prefix("dice_"))
    return out


def phi(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def pair_stats(w: pd.DataFrame, a: str, b: str) -> dict:
    """phi and co-failure lift, averaged over lesion-size strata (as in eval/analyze.py)."""
    phis, lifts = [], []
    for _, s in w.groupby("size_stratum"):
        fa, fb = s[f"fail_{a}"].values.astype(float), s[f"fail_{b}"].values.astype(float)
        p = phi(fa, fb)
        if not np.isnan(p):
            phis.append((p, len(s)))
        if fa.mean() > 0 and fb.mean() > 0:
            lifts.append(((fa * fb).mean() / (fa.mean() * fb.mean()), len(s)))
    avg = lambda xs: np.average([x for x, _ in xs], weights=[n for _, n in xs]) if xs else np.nan
    fa, fb = w[f"fail_{a}"].values, w[f"fail_{b}"].values
    return {"phi": avg(phis), "lift": avg(lifts),
            "p_fail_a": fa.mean(), "p_fail_b": fb.mean(), "p_both": (fa & fb).mean(),
            "p_b_given_a": (fa & fb).sum() / fa.sum() if fa.sum() else np.nan,
            "p_a_given_b": (fa & fb).sum() / fb.sum() if fb.sum() else np.nan}


def panel_summary(w: pd.DataFrame, family: str) -> dict:
    n = len(MODELS)
    majority = n // 2 + 1  # 3 of 4, 2 of 3
    f = w[[f"fail_{m}" for m in MODELS]].values
    p = f.mean(axis=0)
    k = f.sum(axis=1)
    all_fail, expected = (k == n).mean(), float(np.prod(p))
    row = {"family": family, "n_units": len(w), "n_images": w.sample_id.nunique(),
           **{f"fail_{m}": v for m, v in zip(MODELS, p)},
           **{f"p_{i}_of_{n}_fail": (k == i).mean() for i in range(n + 1)},
           "p_all_fail": all_fail, "p_all_fail_if_independent": expected,
           "all_fail_lift": all_fail / expected if expected else np.nan,
           "p_majority_fail": (k >= majority).mean()}
    if family == "wrong_lesion":
        # "Same incorrect answer": every model's wrong-label mask lands on the real lesion (Dice >= 0.5),
        # i.e. the models outline the real lesion and call it the wrong organ.
        on_lesion = (w[[f"dice_{m}" for m in MODELS]].values >= 0.5)
        row["p_all_mask_on_true_lesion"] = on_lesion.all(axis=1).mean()
        row[f"p_{majority}plus_mask_on_true_lesion"] = (on_lesion.sum(axis=1) >= majority).mean()
    return row


def grouping_contrast(w: pd.DataFrame, family: str, rng: np.random.Generator) -> list[dict]:
    """Mean phi of same-group pairs minus mean phi of cross-group pairs, with an image-level
    cluster bootstrap CI (all prompts of one image are resampled together)."""
    pairs = list(itertools.combinations(MODELS, 2))

    def contrast(sub: pd.DataFrame) -> dict:
        ph = {pr: pair_stats(sub, *pr)["phi"] for pr in pairs}
        out = {}
        for name, g in GROUPINGS.items():
            within = [v for (a, b), v in ph.items() if g[a] == g[b] and not np.isnan(v)]
            between = [v for (a, b), v in ph.items() if g[a] != g[b] and not np.isnan(v)]
            out[name] = (np.mean(within) if within else np.nan, np.mean(between) if between else np.nan)
        return out

    point = contrast(w)
    groups = {s: idx for s, idx in w.groupby("sample_id").indices.items()}
    ids = np.array(list(groups))
    boots = {name: [] for name in GROUPINGS}
    for _ in range(N_BOOT):
        take = np.concatenate([groups[s] for s in rng.choice(ids, len(ids))])
        for name, (wi, be) in contrast(w.iloc[take]).items():
            boots[name].append(wi - be)
    rows = []
    for name, (wi, be) in point.items():
        d = np.array(boots[name], dtype=float)
        d = d[~np.isnan(d)]
        rows.append({"family": family, "grouping": name, "within_mean_phi": wi, "between_mean_phi": be,
                     "difference": wi - be,
                     "ci_lo": np.quantile(d, 0.025) if len(d) else np.nan,
                     "ci_hi": np.quantile(d, 0.975) if len(d) else np.nan})
    return rows


def mask_agreement(w: pd.DataFrame, results: Path, manifest: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mask overlap between models (needs each model's predictions.jsonl and masks/ under `results`).

    pairwise: per family and model pair, mean Dice between the two models' masks and the share of
              units where both drew a mask and they overlap with Dice >= 0.7.
    subsets:  consensus (every model in the subset drew a mask, min pairwise Dice >= 0.7) for the
              full panel and every three-model subset, with the share of consensus units that are wrong.
    """
    from common.io import load_mask, read_jsonl, read_manifest
    from eval.metrics import dice

    shapes = {r["sample_id"]: (int(r["height"]), int(r["width"])) for r in read_manifest(manifest)}
    paths = {(p["model"], p["prompt_id"]): p["mask_path"]
             for m in MODELS for p in read_jsonl(results / m / "predictions.jsonl")}
    pairs = list(itertools.combinations(MODELS, 2))
    rows = []
    for pid, r in w.iterrows():
        masks = {m: load_mask(paths[(m, pid)], shapes[r.sample_id]) for m in MODELS}
        rows.append({"prompt_id": pid, **{f"{a}|{b}": dice(masks[a], masks[b]) for a, b in pairs},
                     **{f"has_{m}": masks[m].any() for m in MODELS}})
    md = pd.DataFrame(rows).set_index("prompt_id")
    w = w.join(md)

    pair_rows, subset_rows = [], []
    subsets = [tuple(MODELS)] + list(itertools.combinations(MODELS, len(MODELS) - 1))
    for fam, sel in FAMILIES.items():
        sub = w[sel(w)]
        if sub.empty:
            continue
        for a, b in pairs:
            both = sub[f"has_{a}"] & sub[f"has_{b}"]
            pair_rows.append({"family": fam, "model_a": a, "model_b": b, "n_units": len(sub),
                              "mean_mask_dice": sub[f"{a}|{b}"].mean(),
                              "mean_mask_dice_both_drew": sub.loc[both, f"{a}|{b}"].mean(),
                              "p_agree_07": (both & (sub[f"{a}|{b}"] >= 0.7)).mean()})
        for s in subsets:
            sp = list(itertools.combinations(s, 2))
            drew = np.logical_and.reduce([sub[f"has_{m}"] for m in s])
            mind = np.minimum.reduce([sub[f"{a}|{b}"] for a, b in sp])
            cons = drew & (mind >= 0.7)
            wrong = np.logical_and.reduce([sub[f"fail_{m}"] for m in s])
            subset_rows.append({"family": fam, "subset": "+".join(s), "n_units": len(sub),
                                "n_consensus": int(cons.sum()), "consensus_rate": cons.mean(),
                                "consensus_wrong_rate": wrong[cons].mean() if cons.any() else np.nan})
    return pd.DataFrame(pair_rows), pd.DataFrame(subset_rows)


def plot(pairs: pd.DataFrame, figures: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fams = [f for f in ["true_lesion", "wrong_lesion", "normal_all"] if f in set(pairs.family)]
    titles = {"true_lesion": "Correct / paraphrase\n(lesion images)", "wrong_lesion": "Wrong label\n(lesion images)",
              "normal_all": "All text prompts\n(normal images)"}
    n = len(MODELS)
    fig, axes = plt.subplots(1, len(fams), figsize=(5 * len(fams), 4.4), gridspec_kw={"wspace": 0.55},
                             squeeze=False)
    axes = axes[0]
    for ax, fam in zip(axes, fams):
        M = np.full((n, n), np.nan)
        for _, r in pairs[pairs.family == fam].iterrows():
            i, j = MODELS.index(r.model_a), MODELS.index(r.model_b)
            M[i, j] = M[j, i] = r.phi
        np.fill_diagonal(M, 1)
        im = ax.imshow(M, vmin=-0.2, vmax=1, cmap="viridis")
        for i in range(n):
            for j in range(n):
                txt = "n/a" if np.isnan(M[i, j]) else f"{M[i, j]:.2f}"
                ax.text(j, i, txt, ha="center", va="center", color="w" if (np.isnan(M[i, j]) or M[i, j] < 0.6) else "k")
        ax.set_xticks(range(n), MODELS, rotation=30, ha="right")
        ax.set_yticks(range(n), MODELS)
        ax.set_title(titles[fam])
    fig.colorbar(im, ax=axes, shrink=0.8, label="failure correlation (phi, size-stratified)")
    fig.savefig(figures / "cofailure_phi.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    global MODELS
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-prediction", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--figures", type=Path)
    ap.add_argument("--results", type=Path,
                    help="folder holding <model>/predictions.jsonl and masks for every model; adds mask-overlap tables")
    ap.add_argument("--manifest", type=Path, default=Path("data/manifests/busi_single_lesion.csv"))
    ap.add_argument("--models", default=",".join(MODELS),
                    help="comma-separated panel (default: the four BUSI text models); needs PROMPT_TYPE and SAM entries")
    args = ap.parse_args()
    MODELS = args.models.split(",")
    args.out.mkdir(parents=True, exist_ok=True)

    w = wide(load(args.per_prediction))
    rng = np.random.default_rng(0)
    panel, pairs, contrasts = [], [], []
    for fam, sel in FAMILIES.items():
        sub = w[sel(w)]
        if sub.empty:  # e.g. CVC has no lesion-free images
            continue
        panel.append(panel_summary(sub, fam))
        for a, b in itertools.combinations(MODELS, 2):
            pairs.append({"family": fam, "model_a": a, "model_b": b,
                          "same_prompt_type": PROMPT_TYPE[a] == PROMPT_TYPE[b],
                          "same_sam_decoder": SAM[a] == SAM[b], **pair_stats(sub, a, b)})
        if fam in ("true_lesion", "wrong_lesion", "normal_all"):
            contrasts += grouping_contrast(sub, fam, rng)
    pd.DataFrame(panel).to_csv(args.out / "panel_cofailure.csv", index=False)
    pairs = pd.DataFrame(pairs)
    pairs.to_csv(args.out / "pairwise_dependence.csv", index=False)
    pd.DataFrame(contrasts).to_csv(args.out / "grouping_contrast.csv", index=False)
    if args.figures:
        args.figures.mkdir(parents=True, exist_ok=True)
        plot(pairs, args.figures)
    if args.results:
        mask_pairs, subsets = mask_agreement(w, args.results, args.manifest)
        mask_pairs.to_csv(args.out / "pairwise_mask_agreement.csv", index=False)
        subsets.to_csv(args.out / "subset_consensus.csv", index=False)
    print(f"{len(w)} prompt units answered by all of {MODELS} -> {args.out}")


if __name__ == "__main__":
    main()
