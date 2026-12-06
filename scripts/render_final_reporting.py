#!/usr/bin/env python3
"""Render compact paper figures from scripts/summarize_final_reporting.py outputs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

# File-only rendering must not try to initialise macOS's GUI backend.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/final_reporting/figures"


def errorbar(ax, x, rate, lo, hi, **kwargs):
    if np.isnan(rate):
        return
    # Clamp round-off at exact 0/1 proportions (e.g., a Wilson upper bound of
    # 0.9999999999999999) because Matplotlib rejects even tiny negative bars.
    ax.errorbar(x, rate, yerr=[[max(0.0, rate - lo)], [max(0.0, hi - rate)]], fmt="o", capsize=3, **kwargs)


def primary_by_dataset(frame: pd.DataFrame) -> None:
    q = frame[(frame.panel == "primary_m3_unibiomed_medplib")
              & frame.has_lesion.astype(bool)
              & frame.prompt_family.isin(["correct_or_paraphrase", "wrong_label"])].copy()
    datasets = [x for x in ("busi", "kvasir", "cvc", "dmid") if x in set(q.dataset)]
    labels = {"correct_or_paraphrase": "Correct / paraphrased", "wrong_label": "Wrong label"}
    colors = {"correct_or_paraphrase": "#2878B5", "wrong_label": "#C23B22"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    for j, metric in enumerate(("consensus_coverage", "consensus_all_error")):
        ax = axes[j]
        for i, family in enumerate(labels):
            g = q[q.prompt_family == family].set_index("dataset").reindex(datasets)
            offset = -.16 if i == 0 else .16
            xs = np.arange(len(datasets)) + offset
            for x, r in zip(xs, g.itertuples()):
                errorbar(ax, x, getattr(r, f"{metric}_rate"), getattr(r, f"{metric}_ci95_lo"),
                         getattr(r, f"{metric}_ci95_hi"), color=colors[family], label=labels[family] if x == xs[0] else None)
                if metric == "consensus_all_error" and r.consensus_all_error_n:
                    ax.annotate(f"{int(r.consensus_all_error_k)}/{int(r.consensus_all_error_n)}", (x, getattr(r, f"{metric}_rate")),
                                xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7)
        ax.set_xticks(np.arange(len(datasets)), [d.upper() for d in datasets])
        ax.set_ylim(-.06, 1.08)
        ax.set_ylabel("Rate")
        ax.set_title("Consensus coverage" if metric == "consensus_coverage" else "All-model error among consensus")
        ax.grid(axis="y", alpha=.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "primary_consensus_by_dataset.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def panel_sensitivity(frame: pd.DataFrame) -> None:
    families = ("correct_or_paraphrase", "wrong_label")
    rows = []
    for (panel, family), g in frame[frame.has_lesion.astype(bool)].groupby(["panel", "prompt_family"]):
        if family not in families:
            continue
        consensus = int(g.consensus_coverage_k.sum())
        eligible = int(g.consensus_coverage_n.sum())
        errors = int(g.consensus_all_error_k.sum())
        rate = errors / consensus if consensus else np.nan
        # Wilson interval imported by preserving the simple closed form locally.
        if consensus:
            z=1.96; p=rate; den=1+z*z/consensus; cen=(p+z*z/(2*consensus))/den
            half=z*np.sqrt((p*(1-p)+z*z/(4*consensus))/consensus)/den
            lo,hi=max(0,cen-half),min(1,cen+half)
        else: lo=hi=np.nan
        rows.append((panel, family, consensus, eligible, rate, lo, hi))
    q = pd.DataFrame(rows, columns=["panel","family","consensus","eligible","rate","lo","hi"])
    order = ["primary_m3_unibiomed_medplib", "leave_m3", "leave_unibiomed", "leave_medplib", "all_four"]
    pretty = {"primary_m3_unibiomed_medplib":"Primary", "leave_m3":"− Medical SAM3", "leave_unibiomed":"− UniBiomed", "leave_medplib":"− MedPLIB", "all_four":"All four"}
    q["panel"] = pd.Categorical(q.panel, order, ordered=True); q=q.sort_values("panel")
    fig, ax = plt.subplots(figsize=(8, 3.5), constrained_layout=True)
    color={"correct_or_paraphrase":"#2878B5", "wrong_label":"#C23B22"}
    for i, family in enumerate(families):
        g=q[q.family==family]; xs=np.arange(len(order))+(-.15 if i==0 else .15)
        for x,r in zip(xs,g.itertuples()):
            errorbar(ax,x,r.rate,r.lo,r.hi,color=color[family],label=("Correct / paraphrased" if i==0 and x==xs[0] else "Wrong label" if i==1 and x==xs[0] else None))
            ax.annotate(f"{r.consensus}/{r.eligible}", (x,r.rate), xytext=(0,7), textcoords="offset points", ha="center", fontsize=7)
    ax.set_xticks(np.arange(len(order)), [pretty[x] for x in order])
    ax.set_ylim(-.06,1.08); ax.set_ylabel("All-model error among consensus")
    ax.set_title("Agreement sensitivity across text-model panels")
    ax.grid(axis="y",alpha=.25); ax.legend(frameon=False,fontsize=8)
    fig.savefig(OUT / "consensus_panel_sensitivity.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table = pd.read_csv(ROOT / "results/final_reporting/consensus_panel_sensitivity_ci.csv")
    primary_by_dataset(table)
    panel_sensitivity(table)
    print(f"Final reporting figures -> {OUT}")

if __name__ == "__main__":
    main()
