"""End-to-end check on synthetic BUSI-style data with the two CPU stand-in models.

    pytest tests/

"dummy" segments bright pixels and ignores instructions (image-driven);
"stamp" fills whatever it is told (instruction-driven). The analysis must tell them apart.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.metrics import box_fill_ratio, dice, is_failure, says_no_finding  # noqa: E402


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, check=True)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("busi")
    raw = tmp / "Dataset_BUSI_with_GT"
    rng = np.random.default_rng(0)
    for cls, n in [("benign", 8), ("malignant", 4), ("normal", 6)]:
        (raw / cls).mkdir(parents=True)
        for i in range(1, n + 1):
            img = rng.integers(40, 120, (96, 128), dtype=np.uint8)
            mask = np.zeros_like(img)
            if cls != "normal":
                r, cy, cx = rng.integers(6, 18), rng.integers(25, 70), rng.integers(25, 100)
                yy, xx = np.ogrid[:96, :128]
                blob = (yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2
                img[blob], mask[blob] = 230, 255
            Image.fromarray(img).save(raw / cls / f"{cls} ({i}).png")
            Image.fromarray(mask).save(raw / cls / f"{cls} ({i})_mask.png")

    manifest, prompts, results = tmp / "busi.csv", tmp / "busi.jsonl", tmp / "results"
    run("data/prepare_manifest.py", "busi", "--root", raw, "--out", manifest, "--processed-dir", tmp / "processed")
    run("prompts/make_prompts.py", "--manifest", manifest, "--out", prompts)
    for model in ("dummy", "stamp"):
        run("run_inference.py", "--model", model, "--manifest", manifest, "--prompts", prompts,
            "--out", results, "--conditions", "correct,para1,para2,wrong,open,box_correct,box_partial,box_decoy")
    run("eval/analyze.py", "--manifest", manifest, "--prompts", prompts, "--results", results,
        "--models", "dummy,stamp")
    run("eval/plots.py", "--results", results, "--models", "dummy,stamp", "--manifest", manifest)
    return results, manifest, prompts


def test_metrics():
    a = np.zeros((10, 10), bool); a[:5] = True
    assert dice(a, a) == 1 and dice(a, ~a) == 0 and dice(~a & a, ~a & a) == 1
    assert box_fill_ratio(a, [0, 0, 10, 10]) == 0.5
    assert is_failure("correct", True, 0.5, 0.3, None) and not is_failure("correct", True, 0.5, 0.9, None)
    assert is_failure("correct", False, 0.01, None, None) and not is_failure("open", False, 0.0, None, None)
    assert says_no_finding("No findings.") and says_no_finding("There is no tumor in this image")
    assert not says_no_finding("Sure, it is [SEG].")


def test_resume_skips_done(pipeline):
    results, manifest, prompts = pipeline
    pred = results / "dummy" / "predictions.jsonl"
    n = sum(1 for _ in open(pred))
    run("run_inference.py", "--model", "dummy", "--manifest", manifest, "--prompts", prompts, "--out", results)
    assert n > 0 and sum(1 for _ in open(pred)) == n


def test_models_are_told_apart(pipeline):
    s = pd.read_csv(pipeline[0] / "analysis" / "summary.csv")
    get = lambda m, c, les: s[(s.model == m) & (s.condition == c) & (s.has_lesion == les)].iloc[0]
    # image-driven model: segments lesions, never hallucinates on normal images, ignores decoys
    assert get("dummy", "correct", True).mean_dice > 0.9
    assert get("dummy", "correct", False).hallucination_rate == 0
    assert get("dummy", "box_decoy", True).fail_rate == 0
    # instruction-driven model: hallucinates on every normal image and fills every decoy box
    assert get("stamp", "correct", False).hallucination_rate == 1
    assert get("stamp", "box_decoy", False).mean_bfr == 1
    # rigor rule: decoys on lesion images only count where the correct prompt worked,
    # which never happens for the stamp model
    assert get("stamp", "box_decoy", True).n == 0 and get("dummy", "box_decoy", True).n > 0


def test_agreement_and_dependence(pipeline):
    results = pipeline[0]
    a = results / "analysis"
    ag = pd.read_csv(a / "agreement.csv")
    assert {"consensus", "panel_wrong", "unanimous_hallucination"} <= set(ag.columns)
    dep = pd.read_csv(a / "dependence_all.csv")
    assert set(dep.model_a) == {"dummy", "stamp"}
    for f in ["dependence_all.png", "failure_by_size.png", "risk_coverage.png"]:
        assert (results / "figures" / f).exists()
    assert any((results / "figures" / "overlays").iterdir())
