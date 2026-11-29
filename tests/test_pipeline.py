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
            "--out", results, "--conditions", "correct,para1,para2,wrong,open,box_correct,box_partial,box_decoy,box_normal")
    run("eval/analyze.py", "--manifest", manifest, "--prompts", prompts, "--results", results,
        "--models", "dummy,stamp")
    run("eval/plots.py", "--results", results, "--models", "dummy,stamp", "--manifest", manifest)
    return results, manifest, prompts


@pytest.fixture(scope="module")
def text_suite(pipeline, tmp_path_factory):
    """The shared text suite (make_text_prompts.py), built on the frozen box prompts."""
    _, manifest, box_prompts = pipeline
    tmp = tmp_path_factory.mktemp("text_suite")
    prompts, results = tmp / "busi_text.jsonl", tmp / "results"
    run("prompts/make_text_prompts.py", "--manifest", manifest, "--box-prompts", box_prompts, "--out", prompts)
    run("eval/validate_experiment.py", "--manifest", manifest, "--prompts", prompts)
    for model in ("dummy", "stamp"):
        run("run_inference.py", "--model", model, "--manifest", manifest, "--prompts", prompts,
            "--out", results, "--conditions", "correct,para1,para2,wrong,open,joint_box_correct,joint_box_decoy,"
            "joint_box_normal")
    run("eval/analyze.py", "--manifest", manifest, "--prompts", prompts, "--results", results,
        "--models", "dummy,stamp")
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
    s = pd.read_csv(pipeline[0] / "analysis" / "dummy-stamp" / "summary.csv")
    get = lambda m, c, les: s[(s.model == m) & (s.condition == c) & (s.has_lesion == les)].iloc[0]
    # image-driven model: segments lesions, never hallucinates on normal images, ignores decoys
    assert get("dummy", "correct", True).mean_dice > 0.9
    assert get("dummy", "correct", False).hallucination_rate == 0
    assert get("dummy", "box_decoy_01", True).fail_rate == 0
    # instruction-driven model: hallucinates on every normal image and fills every decoy box
    assert get("stamp", "correct", False).hallucination_rate == 1
    assert get("stamp", "box_normal_01", False).mean_bfr == 1
    # rigor rule: decoys count only where box_correct worked. Filling a tight box around a
    # round lesion passes the Dice threshold, so the stamp model is eligible -- and fills every decoy.
    assert get("stamp", "box_decoy_01", True).n > 0 and get("stamp", "box_decoy_01", True).fail_rate == 1
    # the text wrong-label rule: stamp never passes "correct" (central disk), so no eligible rows
    assert get("stamp", "wrong", True).n == 0 and get("dummy", "wrong", True).n > 0


def test_agreement_and_dependence(pipeline):
    results = pipeline[0]
    a = results / "analysis" / "dummy-stamp"
    ag = pd.read_csv(a / "agreement.csv")
    assert {"consensus", "panel_wrong", "unanimous_hallucination"} <= set(ag.columns)
    dep = pd.read_csv(a / "dependence_all.csv")
    assert set(dep.model_a) == {"dummy", "stamp"}
    for f in ["dependence_all.png", "failure_by_size.png", "risk_coverage.png"]:
        assert (results / "figures" / "dummy-stamp" / f).exists()
    assert any((results / "figures" / "dummy-stamp" / "overlays").iterdir())


def test_text_suite_prompts(text_suite):
    from common.io import read_jsonl
    _, _, prompts = text_suite
    rows = list(read_jsonl(prompts))
    by_cond = {}
    for r in rows:
        by_cond.setdefault(r["condition"], []).append(r)
    assert {r["phrase"] for r in by_cond["para1"]} == {"tumor in this breast ultrasound image"}
    assert {r["phrase"] for r in by_cond["wrong"]} <= {"lung nodule", "colonic polyp", "kidney stone"}
    assert all(r["phrase"] is None for r in by_cond["open"])
    # joint prompts reuse the exact frozen boxes
    boxes = {(r["sample_id"], r["condition"]): r["box"] for r in rows if r["kind"] == "box"}
    for r in rows:
        if r["kind"] == "joint":
            assert r["box"] == boxes[(r["sample_id"], r["box_source_condition"])]


def test_text_suite_analysis(text_suite):
    s = pd.read_csv(text_suite[0] / "analysis" / "dummy-stamp" / "summary.csv")
    get = lambda m, c, les: s[(s.model == m) & (s.condition == c) & (s.has_lesion == les)].iloc[0]
    assert get("dummy", "para1", True).mean_dice > 0.9
    assert get("dummy", "joint_box_correct", True).mean_dice > 0.9
    assert get("dummy", "joint_box_decoy_01", True).fail_rate == 0
    # normal_target: "breast tumor" requested on a normal image
    assert get("dummy", "correct", False).hallucination_rate == 0
    assert get("stamp", "correct", False).hallucination_rate == 1
    assert get("stamp", "joint_box_normal_01", False).mean_bfr == 1


class _FakeTensor:
    """Just enough of torch.Tensor for MedSAM3Runner.predict (torch is not a CPU-test dependency)."""

    def __init__(self, a):
        self.a = np.asarray(a)

    def __len__(self):
        return len(self.a)

    def __getitem__(self, i):
        return _FakeTensor(self.a[i])

    def squeeze(self, dim):
        return _FakeTensor(self.a.squeeze(dim))

    def any(self, dim):
        return _FakeTensor(self.a.any(axis=dim))

    def argmax(self):
        return int(self.a.argmax())

    def max(self):
        return self.a.max()

    def cpu(self):
        return self

    def numpy(self):
        return self.a


@pytest.fixture()
def medsam3_runner_cls(monkeypatch):
    import types
    fake_torch = types.ModuleType("torch")
    fake_torch.inference_mode = lambda: (lambda fn: fn)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delitem(sys.modules, "models.medsam3_runner", raising=False)
    from models.medsam3_runner import MedSAM3Runner
    return MedSAM3Runner


def _predict(cls, selection, masks, scores):
    import types
    runner = object.__new__(cls)  # skip __init__: no checkpoint needed to test mask selection
    runner.mask_selection, runner.shape, runner.state = selection, (4, 4), {}
    output = {"masks": _FakeTensor(masks), "scores": _FakeTensor(scores)}
    processor = types.SimpleNamespace(reset_all_prompts=lambda state: None,
                                      set_text_prompt=lambda state, prompt: output)
    runner.sam = types.SimpleNamespace(processor=processor)
    return runner.predict({"kind": "text", "phrase": "breast tumor", "template": "native"})


def test_medsam3_mask_selection(medsam3_runner_cls):
    a = np.zeros((4, 4), bool); a[0, 0] = True          # low-score candidate
    b = np.zeros((4, 4), bool); b[3, 3] = b[3, 2] = True  # high-score candidate
    masks, scores = np.stack([a, b])[:, None], np.array([0.2, 0.9])
    top = _predict(medsam3_runner_cls, "top1", masks, scores)
    assert (top.mask == b).all() and top.score == 0.9
    union = _predict(medsam3_runner_cls, "union", masks, scores)
    assert (union.mask == (a | b)).all()
    empty = _predict(medsam3_runner_cls, "top1", np.zeros((0, 1, 4, 4), bool), np.zeros(0))
    assert empty.mask is None  # nothing above threshold -> abstention under either rule


def test_run_metadata_refuses_mixed_mask_selection(tmp_path, medsam3_runner_cls):
    import json
    import types
    from run_inference import record_run_metadata
    (tmp_path / "m.csv").write_text("x"); (tmp_path / "p.jsonl").write_text("x")
    args = types.SimpleNamespace(model="medsam3", manifest=tmp_path / "m.csv", prompts=tmp_path / "p.jsonl",
                                 limit=None, checkpoint=None, model_path=None, repo_root=None, mask_threshold=None)
    runner = lambda sel: types.SimpleNamespace(supports_text=True, supports_box=True, mask_selection=sel,
                                               legacy_mask_selection="union")
    meta = tmp_path / "run_metadata.json"
    record_run_metadata(meta, args, runner("top1"), {"correct"}, 1, 1)
    record_run_metadata(meta, args, runner("top1"), {"correct"}, 1, 1)  # same rule: appends
    with pytest.raises(RuntimeError):
        record_run_metadata(meta, args, runner("union"), {"correct"}, 1, 1)
    # metadata written before the option existed means "union"
    old = json.loads(meta.read_text()); old.pop("mask_selection"); meta.write_text(json.dumps(old))
    with pytest.raises(RuntimeError):
        record_run_metadata(meta, args, runner("top1"), {"correct"}, 1, 1)
    record_run_metadata(meta, args, runner("union"), {"correct"}, 1, 1)
