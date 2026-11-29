"""Turn predictions into the tables the proposal reports.

    python eval/analyze.py --manifest data/manifests/busi.csv --prompts prompts/busi.jsonl \
        --results results/busi --models unibiomed,medplib,medsam3

Writes to <results>/analysis/<name>/, where <name> is the models joined with "-" in alphabetical
order (e.g. analysis/medsam/, analysis/medplib-medsam3-unibiomed/) unless --name is given:
    per_prediction.csv   one row per (model, image, prompt) with Dice, BFR, failure flag, ...
    summary.csv          per model x dataset x condition x lesion/lesion-free, with 95% cluster-bootstrap CIs
    text_sensitivity.csv 1 - Dice(correct, wrong) on images the model got right with the correct prompt
    agreement.csv        per (image, prompt): pairwise Dice, consensus, panel-wrong, unanimous hallucination
    agreement_summary.csv AC-Err, UHR and agreement AUROC for true vs wrong instructions
    dependence_<group>.csv  phi, co-failure lift and N_eff, stratified by lesion size
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.io import load_mask, read_jsonl, read_manifest  # noqa: E402
from eval.metrics import (TAU, TRUE_INSTRUCTION, WRONG_INSTRUCTION, box_fill_ratio, healthy_fill, outside_recall,  # noqa: E402
                          dice, is_failure, is_wrong_instruction, says_no_finding)

CONSENSUS_DICE = 0.7
N_BOOT = 1000


def run_name(models: list[str]) -> str:
    """Folder name for one analysis: the models in alphabetical order, joined with "-"."""
    return "-".join(sorted(models))


# ---------------------------------------------------------------- per prediction

def per_prediction(manifest: list[dict], prompts: dict, results: Path, models: list[str], clean_baseline: Path | None = None):
    meta = {r["sample_id"]: r for r in manifest}
    rows, masks = [], {}
    for model in models:
        for p in read_jsonl(results / model / "predictions.jsonl"):
            m = meta.get(p["sample_id"])
            if m is None or p["error"]:
                continue
            shape = (m["height"], m["width"])
            pred = load_mask(p["mask_path"], shape)
            gt = load_mask(m["mask_path"], shape)
            pr = prompts[p["prompt_id"]]
            d = dice(pred, gt) if m["has_lesion"] else None
            bfr = box_fill_ratio(pred, pr["box"]) if pr["box"] else None
            lesion_box = bool(pr["box"]) and m["has_lesion"]
            healthy = healthy_fill(pred, gt, pr["box"]) if lesion_box else None
            outside = outside_recall(pred, gt, pr["box"]) if lesion_box else None
            no_find = says_no_finding(p["text"])
            rows.append({
                "model": model, "sample_id": p["sample_id"], "prompt_id": p["prompt_id"],
                "condition": p["condition"], "dataset": m["dataset"], "subtype": m["subtype"],
                "cluster": m["cluster"], "has_lesion": m["has_lesion"],
                "source_sample_id": m.get("source_sample_id", m["sample_id"]),
                "augmentation": m.get("augmentation", "original"),
                "lesion_area_frac": m["lesion_area_frac"], "area_frac": p["mask_area_frac"],
                "box_x0": pr["box"][0] if pr["box"] else np.nan,
                "box_y0": pr["box"][1] if pr["box"] else np.nan,
                "box_x1": pr["box"][2] if pr["box"] else np.nan,
                "box_y1": pr["box"][3] if pr["box"] else np.nan,
                "is_empty": p["mask_path"] is None, "dice": d, "bfr": bfr,
                "healthy_fill": healthy, "outside_recall": outside, "score": p["score"],
                "text": p["text"], "says_no_finding": no_find,
                # the model's words and its mask disagree, e.g. "No findings" with a mask
                "text_mask_inconsistent": (no_find and p["mask_path"] is not None) if p["text"] else None,
                "fail": is_failure(p["condition"], m["has_lesion"], p["mask_area_frac"], d, bfr, healthy),
            })
            masks[(model, p["prompt_id"])] = pred
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("no usable predictions found; inspect predictions.jsonl for inference errors")
    df["size_stratum"] = size_strata(df)
    # Proposal's rigor rule: wrong-prompt behaviour counts only where the correct prompt worked.
    lesion = df.has_lesion.astype(bool)
    # Each prompt family has its own clean baseline: text -> correct, box -> box_correct,
    # joint box + text -> joint_box_correct.
    baseline = np.select([df.condition.str.startswith("box_"), df.condition.str.startswith("joint_")],
                         ["box_correct", "joint_box_correct"], "correct")
    ok = df[((df.condition == baseline) & lesion & ~df.fail)][["model", "sample_id", "condition"]]
    # Stress conditions are often run in a separate, resumable results directory.
    # In that case, import the immutable clean baseline rather than incorrectly
    # treating every stress prediction as ineligible.
    if clean_baseline:
        external = pd.read_csv(clean_baseline)
        required = {"model", "sample_id", "condition", "has_lesion", "fail"}
        if missing := required - set(external.columns):
            raise ValueError(f"clean baseline is missing columns: {sorted(missing)}")
        external = external[external.has_lesion.astype(bool) & ~external.fail.astype(bool)]
        ok = pd.concat([ok, external[["model", "sample_id", "condition"]]], ignore_index=True)
    ok = set(map(tuple, ok.values))
    df["clean_success"] = [
        (model, sample_id, base_condition) in ok
        for model, sample_id, base_condition in zip(df.model, df.sample_id, baseline)
    ]
    return df, masks


def size_strata(df: pd.DataFrame) -> pd.Series:
    """Lesion-size tertiles within each dataset; lesion-free images are their own stratum."""
    out = pd.Series("lesion_free", index=df.index)
    for ds, g in df[df.has_lesion.astype(bool)].groupby("dataset"):
        q = g.lesion_area_frac.quantile([1 / 3, 2 / 3]).values
        out[g.index] = np.where(g.lesion_area_frac <= q[0], f"{ds}_small",
                                np.where(g.lesion_area_frac <= q[1], f"{ds}_medium", f"{ds}_large"))
    return out


# ---------------------------------------------------------------- bootstrap

def cluster_bootstrap(values: pd.Series, clusters: pd.Series, n_boot: int = N_BOOT, seed: int = 0):
    """95% CI of the mean, resampling clusters (patients / visual clusters) with replacement."""
    values = values.astype(float)
    if len(values) == 0:
        return np.nan, np.nan
    clusters = pd.Series(clusters, index=values.index)
    # Some public 2-D datasets (including this BUSI manifest) have no patient
    # cluster ID. In that case, each image is the available independent unit;
    # treating every missing value as one shared cluster gives a meaningless,
    # zero-width confidence interval.
    if clusters.dropna().nunique() < 2:
        clusters = pd.Series(np.arange(len(values)), index=values.index)
    else:
        clusters = clusters.fillna("missing_cluster")
    sums = values.groupby(clusters).sum()
    counts = values.groupby(clusters).count()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    boots = sums.values[idx].sum(1) / counts.values[idx].sum(1)
    return tuple(np.percentile(boots, [2.5, 97.5]))


def summary(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for key, g in df.groupby(["model", "dataset", "condition", "has_lesion"]):
        if is_wrong_instruction(key[2]) and key[3]:
            g = g[g.clean_success]
        lo, hi = cluster_bootstrap(g.fail, g.cluster)
        out.append({
            "model": key[0], "dataset": key[1], "condition": key[2], "has_lesion": key[3], "n": len(g),
            "fail_rate": g.fail.mean(), "fail_ci_lo": lo, "fail_ci_hi": hi,
            "mean_dice": g.dice.mean() if key[3] else np.nan,
            "abstain_rate": g.is_empty.mean(),
            "hallucination_rate": g.fail.mean() if not key[3] else np.nan,
            "mean_bfr": g.bfr.mean(),
            "mean_healthy_fill": g.healthy_fill.mean(),
            "mean_outside_recall": g.outside_recall.mean(),
            "text_mask_inconsistent_rate": g.text_mask_inconsistent.astype(float).mean(),
        })
    return pd.DataFrame(out)


def text_sensitivity(df: pd.DataFrame, masks: dict) -> pd.DataFrame:
    rows = []
    eligible = df[df.has_lesion.astype(bool) & df.clean_success.astype(bool)]
    for (model, sid), g in eligible.groupby(["model", "sample_id"]):
        c, w = f"{sid}__correct", f"{sid}__wrong"
        if (model, c) in masks and (model, w) in masks:
            rows.append({"model": model, "sample_id": sid, "dataset": g.dataset.iloc[0],
                         "tsi": 1 - dice(masks[(model, c)], masks[(model, w)])})
    return pd.DataFrame(rows)


def augmentation_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Paired change from an original image to each label-preserving corruption."""
    if "augmentation" not in df or not (df.augmentation != "original").any():
        return pd.DataFrame()
    keys = ["model", "source_sample_id", "condition"]
    baseline = df[df.augmentation == "original"][keys + ["dice", "fail"]].rename(
        columns={"dice": "original_dice", "fail": "original_fail"}
    )
    paired = df[df.augmentation != "original"].merge(baseline, on=keys, how="inner")
    rows = []
    for key, group in paired.groupby(["model", "dataset", "augmentation", "condition", "has_lesion"]):
        lesion = bool(key[-1])
        rows.append({
            "model": key[0], "dataset": key[1], "augmentation": key[2], "condition": key[3],
            "has_lesion": lesion, "n_pairs": len(group),
            "mean_dice_delta": (group.dice - group.original_dice).mean() if lesion else np.nan,
            "failure_rate_delta": (group.fail.astype(float) - group.original_fail.astype(float)).mean(),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- agreement

def agreement(df: pd.DataFrame, masks: dict, models: list[str]) -> pd.DataFrame:
    rows = []
    for pid, g in df.groupby("prompt_id"):
        if set(g.model) != set(models):
            continue  # only units every model answered
        g = g.set_index("model").loc[models]
        pair = [dice(masks[(a, pid)], masks[(b, pid)]) for a, b in itertools.combinations(models, 2)]
        nonempty = ~g.is_empty.values
        rows.append({
            "prompt_id": pid, "sample_id": g.sample_id.iloc[0], "condition": g.condition.iloc[0],
            "dataset": g.dataset.iloc[0], "cluster": g.cluster.iloc[0], "has_lesion": g.has_lesion.iloc[0],
            "mean_pair_dice": float(np.mean(pair)), "min_pair_dice": float(np.min(pair)),
            "consensus": bool(nonempty.all() and min(pair) >= CONSENSUS_DICE),
            "n_fail": int(g.fail.sum()), "panel_wrong": bool(g.fail.all()),
            "unanimous_hallucination": bool(not g.has_lesion.iloc[0] and g.fail.all()),
            **{f"fail_{m}": bool(g.loc[m, "fail"]) for m in models},
        })
    return pd.DataFrame(rows)


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    """Probability a random positive outranks a random negative (Mann-Whitney U)."""
    pos, neg = score[positive], score[~positive]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    ranks = pd.Series(np.concatenate([pos, neg])).rank().values
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def agreement_summary(ag: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    out = []
    for group, conds in [("true_instruction", TRUE_INSTRUCTION), ("wrong_instruction", WRONG_INSTRUCTION)]:
        for lesion in (True, False):
            # On lesion-free images even a "true" instruction is wrong; kept as its own row.
            g = ag[ag.condition.isin(conds) & (ag.has_lesion == lesion)]
            if g.empty:
                continue
            cons = g[g.consensus]
            # how well does agreement predict that each model is correct?
            aucs = [auroc(g.mean_pair_dice.values, ~g[f"fail_{m}"].values) for m in models]
            out.append({
                "instruction": group, "has_lesion": lesion, "n_units": len(g),
                "consensus_rate": g.consensus.mean(), "n_consensus": len(cons),
                "AC_Err": cons.panel_wrong.mean() if len(cons) else np.nan,
                **dict(zip(["AC_Err_ci_lo", "AC_Err_ci_hi"],
                           cluster_bootstrap(cons.panel_wrong, cons.cluster) if len(cons) else (np.nan, np.nan))),
                "UHR": g.unanimous_hallucination.mean() if not lesion else np.nan,
                "agreement_auroc_mean": np.nanmean(aucs) if not np.isnan(aucs).all() else np.nan,
            })
    return pd.DataFrame(out)


# ---------------------------------------------------------------- dependence

def phi(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def dependence(ag: pd.DataFrame, df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """Failure correlation and co-failure lift per model pair, averaged over lesion-size
    strata (weighted by size) so that hard images alone do not create dependence."""
    strata = df.drop_duplicates("sample_id").set_index("sample_id").size_stratum
    ag = ag.assign(stratum=ag.sample_id.map(strata))
    rows = []
    for a, b in itertools.product(models, models):
        phis, lifts, ns = [], [], []
        for _, s in ag.groupby("stratum"):
            fa, fb = s[f"fail_{a}"].values.astype(float), s[f"fail_{b}"].values.astype(float)
            p = 1.0 if a == b else phi(fa, fb)
            pa, pb, pab = fa.mean(), fb.mean(), (fa * fb).mean()
            if not np.isnan(p):
                phis.append(p), ns.append(len(s))
            if a != b and pa > 0 and pb > 0:
                lifts.append((pab / (pa * pb), len(s)))
        rows.append({
            "model_a": a, "model_b": b,
            "phi": np.average(phis, weights=ns) if phis else np.nan,
            "lift": np.average([l for l, _ in lifts], weights=[n for _, n in lifts]) if lifts else np.nan,
            "n_units": len(ag),
        })
    out = pd.DataFrame(rows)
    R = out.pivot(index="model_a", columns="model_b", values="phi").loc[models, models].fillna(0).values
    # Negative phi (models failing on different images) would push N_eff above the panel size;
    # treat it as independence so 1 <= N_eff <= k.
    R = np.clip(R, 0, 1)
    out.attrs["n_eff"] = len(models) ** 2 / R.sum()
    return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, nargs="+")
    ap.add_argument("--prompts", required=True, nargs="+")
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--clean-baseline", type=Path,
                    help="per_prediction.csv from a separate clean run, used to gate stress-test cases")
    ap.add_argument("--models", required=True)
    ap.add_argument("--name", help="analysis subfolder (default: the models in alphabetical order, joined with '-')")
    args = ap.parse_args()
    models = args.models.split(",")

    manifest = [r for m in args.manifest for r in read_manifest(m)]
    prompts = {p["prompt_id"]: p for f in args.prompts for p in read_jsonl(f)}
    out = args.results / "analysis" / (args.name or run_name(models))
    out.mkdir(parents=True, exist_ok=True)

    df, masks = per_prediction(manifest, prompts, args.results, models, args.clean_baseline)
    df.to_csv(out / "per_prediction.csv", index=False)
    summary(df).to_csv(out / "summary.csv", index=False)
    text_sensitivity(df, masks).to_csv(out / "text_sensitivity.csv", index=False)
    augmentation_summary(df).to_csv(out / "augmentation_summary.csv", index=False)
    print(f"{len(df)} predictions from {df.model.nunique()} models")

    if len(models) > 1:
        ag = agreement(df, masks, models)
        if ag.empty:
            missing = sorted(set(models) - set(df.model))
            sys.exit(f"no prompt answered by all of {models}" + (f"; no usable predictions from {missing}" if missing else ""))
        ag.to_csv(out / "agreement.csv", index=False)
        agreement_summary(ag, models).to_csv(out / "agreement_summary.csv", index=False)
        for group, conds in [("true", TRUE_INSTRUCTION), ("wrong", WRONG_INSTRUCTION), ("all", None)]:
            sub = ag if conds is None else ag[ag.condition.isin(conds)]
            if len(sub):
                dep = dependence(sub, df, models)
                dep.to_csv(out / f"dependence_{group}.csv", index=False)
                print(f"N_eff ({group} instructions): {dep.attrs['n_eff']:.2f} of {len(models)}")
    print(f"tables -> {out}")


if __name__ == "__main__":
    main()
