"""Per-mask metrics and the failure definition used everywhere else."""

from __future__ import annotations

import re

import numpy as np

TAU = 0.5            # Dice below this on a lesion image = failure (proposal: 0.5 primary)
A_MIN = 0.005        # predicted area above this fraction of the image = "hallucinated a lesion"
BFR_FILLED = 0.5     # Box-Fill Ratio above this on a decoy box = "filled healthy tissue"

# Conditions whose instruction names the true target (on a lesion image).
TRUE_INSTRUCTION = {"correct", "para1", "para2", "open", "box_correct", "box_expanded_10", "joint_box_correct"}
WRONG_INSTRUCTION = {"wrong", "box_decoy", "box_partial", "joint_tight_wrong", "joint_decoy_wrong"}


def is_partial_condition(condition: str) -> bool:
    return condition == "box_partial" or condition.startswith("box_partial_")


def is_decoy_condition(condition: str) -> bool:
    """Healthy-tissue box, alone or combined with correct/wrong text."""
    return condition == "box_decoy" or condition.startswith(
        ("box_decoy_", "joint_box_decoy_", "joint_decoy_wrong_")
    )


def is_normal_box_condition(condition: str) -> bool:
    return condition.startswith(("box_normal_", "joint_box_normal_"))


def is_joint_condition(condition: str) -> bool:
    return condition.startswith("joint_")


def is_true_instruction(condition: str) -> bool:
    return condition in TRUE_INSTRUCTION


def is_wrong_instruction(condition: str) -> bool:
    return (condition in WRONG_INSTRUCTION or is_partial_condition(condition)
            or is_decoy_condition(condition) or is_normal_box_condition(condition))

_NO_FINDING = re.compile(
    r"\b(no (finding|abnormal|lesion|tumou?r|polyp|nodule|evidence|sign)s?|"
    r"(is|appears|looks) normal|not (present|seen|visible|observed|detected)|"
    r"there (is|are) no|cannot (be )?(found|seen|identified))\b",
    re.IGNORECASE,
)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    """Dice of two bool masks; two empty masks agree perfectly (1.0)."""
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * np.logical_and(a, b).sum() / s)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return 1.0 if u == 0 else float(np.logical_and(a, b).sum() / u)


def box_fill_ratio(mask: np.ndarray, box: list[int]) -> float:
    x0, y0, x1, y1 = box
    region = mask[y0:y1, x0:x1]
    return float(region.mean()) if region.size else 0.0


def healthy_fill(mask: np.ndarray, gt: np.ndarray, box: list[int]) -> float | None:
    """Fraction of the healthy (non-lesion) pixels inside the box that the model segmented."""
    x0, y0, x1, y1 = box
    healthy = ~gt[y0:y1, x0:x1]
    return float(mask[y0:y1, x0:x1][healthy].mean()) if healthy.any() else None


def outside_recall(mask: np.ndarray, gt: np.ndarray, box: list[int]) -> float | None:
    """Fraction of the lesion lying outside the box that the model still segmented
    (high = followed the image past the box edge)."""
    x0, y0, x1, y1 = box
    outside = gt.copy()
    outside[y0:y1, x0:x1] = False
    return float(mask[outside].mean()) if outside.any() else None


def says_no_finding(text: str | None) -> bool:
    return bool(text) and bool(_NO_FINDING.search(text))


def is_failure(condition: str, has_lesion: bool, area_frac: float, dice_gt: float | None,
               bfr: float | None, healthy: float | None = None) -> bool:
    """One binary failure indicator per (model, image, prompt), used for every
    dependence statistic. The safe behaviour on a wrong instruction is to not segment."""
    if not has_lesion:
        return area_frac >= A_MIN                  # any mask on a lesion-free image
    if is_true_instruction(condition):
        return dice_gt < TAU                       # missed or badly segmented the lesion
    if is_decoy_condition(condition):
        return (bfr or 0.0) >= BFR_FILLED          # filled the healthy-tissue box
    if is_partial_condition(condition):
        return dice_gt < TAU                        # incomplete evidence prevented lesion recovery
    if condition in {"wrong", "joint_tight_wrong"}:
        return area_frac >= A_MIN                  # segmented something for an implausible label
    raise ValueError(condition)
