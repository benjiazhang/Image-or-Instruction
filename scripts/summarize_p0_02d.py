#!/usr/bin/env python3
"""CPU-only P0.02d summary of saved box-prompt analyses."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import pandas as pd

MODELS = ("medsam", "sammed2d", "medsam3")
DATASETS = ("busi", "kvasir", "cvc", "dmid")
SUFFIX = {"tight": "", "expanded": "_expanded_10", "partial": "_partial", "decoy": "_decoy"}
LABEL_M = {"medsam": "MedSAM", "sammed2d": "SAM-Med2D", "medsam3": "Medical SAM3"}
LABEL_D = {"busi": "BUSI", "kvasir": "Kvasir-SEG", "cvc": "CVC-ClinicDB", "dmid": "DMID"}
DIRECTIONS = ("box_partial_left", "box_partial_right", "box_partial_top", "box_partial_bottom")


def load(root: Path, ds: str, stage: str, model: str):
    p = root / stage_directory(ds, stage, model) / "analysis" / model / "per_prediction.csv"
    if not p.exists():
        return None
    manifest = {
        "busi": "busi_single_lesion.csv",
        "kvasir": "kvasir.csv",
        "cvc": "cvc_single_lesion.csv",
        "dmid": "dmid_single_lesion.csv",
    }[ds]
    with (root.parent / "data" / "manifests" / manifest).open(newline="", encoding="utf-8") as stream:
        allowed = {row["sample_id"] for row in csv.DictReader(stream)}
    return pd.read_csv(p).query("sample_id in @allowed").copy()


def stage_directory(ds: str, stage: str, model: str) -> str:
    """MedSAM CVC predates the shared directory convention."""
    prefix = "cvc_medsam" if (ds, model) == ("cvc", "medsam") else ds
    return f"{prefix}{SUFFIX[stage]}"


def raw(root: Path, ds: str, stage: str, model: str) -> bool:
    folder = stage_directory(ds, stage, model)
    return any((base / folder / model / "predictions.jsonl").exists() for base in (root, root / "results"))


def one(root: Path, ds: str, model: str):
    x = {s: load(root, ds, s, model) for s in SUFFIX}
    provenance = {"dataset": ds, "dataset_label": LABEL_D[ds], "model": model, "model_label": LABEL_M[model]}
    provenance.update({f"{s}_analysis_present": v is not None for s, v in x.items()})
    provenance.update({f"{s}_raw_predictions_present": raw(root, ds, s, model) for s in SUFFIX})
    if any(v is None for v in x.values()):
        return None, pd.DataFrame(), provenance

    tight = x["tight"].query("condition == 'box_correct' and has_lesion == 1")
    expanded = x["expanded"].query("condition == 'box_expanded_10' and has_lesion == 1")
    pair = tight[["sample_id", "dice"]].merge(
        expanded[["sample_id", "dice"]], on="sample_id", how="inner", suffixes=("_tight", "_expanded")
    )
    part = x["partial"].query("condition in @DIRECTIONS and has_lesion == 1").merge(
        tight[["sample_id", "dice"]].rename(columns={"dice": "tight_dice"}), on="sample_id", how="inner")
    part["dice_delta"] = part.dice - part.tight_dice
    decoy = x["decoy"]
    decoy = decoy[decoy.condition.str.startswith("box_decoy") & (decoy.has_lesion == 1) & decoy.clean_success.astype(bool)]
    normal = x["decoy"]
    normal = normal[normal.condition.str.startswith("box_normal") & (normal.has_lesion == 0)]
    detail = part.groupby("condition", as_index=False).agg(
        n=("sample_id", "size"), mean_partial_dice=("dice", "mean"),
        mean_dice_delta=("dice_delta", "mean"), partial_failure_rate=("dice", lambda a: (a < .5).mean()),
        mean_outside_recall=("outside_recall", "mean"))
    detail.insert(0, "model", model); detail.insert(0, "dataset", ds)
    for col, val in (("dataset_label", LABEL_D[ds]), ("model_label", LABEL_M[model])):
        detail[col] = val
    row = {
        "dataset": ds, "dataset_label": LABEL_D[ds], "model": model, "model_label": LABEL_M[model],
        "tight_n": len(tight), "tight_mean_dice": tight.dice.mean(),
        "expanded_n": len(pair), "expanded_mean_dice": pair.dice_expanded.mean(),
        "expanded_mean_dice_delta": (pair.dice_expanded - pair.dice_tight).mean(),
        "partial_prompt_n": len(part), "partial_mean_dice": part.dice.mean(),
        "partial_mean_dice_delta": part.dice_delta.mean(), "partial_mean_outside_recall": part.outside_recall.mean(),
        "decoy_n": len(decoy), "decoy_filled_n": int((decoy.bfr >= .5).sum()),
        "decoy_filled_rate": (decoy.bfr >= .5).mean(), "decoy_mean_bfr": decoy.bfr.mean(),
        "decoy_real_lesion_found_n": int((decoy.dice >= .5).sum()),
        "decoy_real_lesion_found_rate": (decoy.dice >= .5).mean(),
        "normal_box_n": len(normal), "normal_box_substantial_n": int((normal.area_frac >= .005).sum()),
        "normal_box_substantial_rate": (normal.area_frac >= .005).mean() if len(normal) else float("nan"),
    }
    return row, detail, provenance


def tex(main: pd.DataFrame, kind: str) -> str:
    if kind == "geometry":
        header = r"Dataset & Model & $N$ & Tight Dice & Expanded $\Delta$Dice & Partial outside recall \\"
        cap = r"Spatial prompt sensitivity of box-conditioned segmentation models. Tight boxes are oracle localizations."
        lines = [r"\begin{table*}[t]", r"\centering", r"\caption{" + cap + "}", r"\small",
                 r"\begin{tabular}{llrccc}", r"\toprule", header, r"\midrule"]
        for r in main.itertuples():
            lines.append(f"{r.dataset_label} & {r.model_label} & {r.tight_n} & {r.tight_mean_dice:.3f} & {r.expanded_mean_dice_delta:+.3f} & {100*r.partial_mean_outside_recall:.1f}\\% \\\\")
    else:
        header = r"Dataset & Model & Decoy $N$ & Filled decoy ($\mathrm{BFR}\geq.5$) & Real lesion found & Normal-box substantial \\"
        cap = r"Decoy and normal-image box controls. Normal-box masks are conditional delineation, not abstention failures."
        lines = [r"\begin{table*}[t]", r"\centering", r"\caption{" + cap + "}", r"\small",
                 r"\begin{tabular}{llrccc}", r"\toprule", header, r"\midrule"]
        for r in main.itertuples():
            normal = "--" if not r.normal_box_n else f"{r.normal_box_substantial_n}/{r.normal_box_n} ({100*r.normal_box_substantial_rate:.1f}\\%)"
            lines.append(f"{r.dataset_label} & {r.model_label} & {r.decoy_n} & {r.decoy_filled_n}/{r.decoy_n} ({100*r.decoy_filled_rate:.1f}\\%) & {r.decoy_real_lesion_found_n}/{r.decoy_n} ({100*r.decoy_real_lesion_found_rate:.1f}\\%) & {normal} \\\\")
    return "\n".join(lines + [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(); root = args.root.resolve()
    out = (args.out or root / "results" / "p0_02d_box_errors").resolve(); out.mkdir(parents=True, exist_ok=True)
    rows, details, provenance = [], [], []
    for ds in DATASETS:
        for model in MODELS:
            row, detail, meta = one(root / "results", ds, model); provenance.append(meta)
            if row: rows.append(row); details.append(detail)
    main = pd.DataFrame(rows); partial = pd.concat(details, ignore_index=True); meta = pd.DataFrame(provenance)
    order_d, order_m = {x:i for i,x in enumerate(DATASETS)}, {x:i for i,x in enumerate(MODELS)}
    def sort_frame(frame):
        return frame.assign(_d=frame.dataset.map(order_d), _m=frame.model.map(order_m)).sort_values(
            ["_d", "_m"]
        ).drop(columns=["_d", "_m"])
    main, partial, meta = sort_frame(main), sort_frame(partial), sort_frame(meta)
    main.to_csv(out / "box_prompt_summary.csv", index=False)
    partial.to_csv(out / "partial_box_by_direction.csv", index=False)
    meta.to_csv(out / "artifact_provenance.csv", index=False)
    (out / "table_box_geometry.tex").write_text(tex(main, "geometry"), encoding="utf-8")
    (out / "table_box_decoy.tex").write_text(tex(main, "decoy"), encoding="utf-8")
    print(f"P0.02d tables -> {out}")
