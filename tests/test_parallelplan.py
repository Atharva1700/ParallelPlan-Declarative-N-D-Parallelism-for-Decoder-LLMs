"""Single-process self-checks (no distributed launch). Run: python -m pytest -q tests
Distributed parity is checked by bench/run_config.py + bench/compare.py (see results/parity.json)."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from parallelplan.model import Cfg, Model, Stage  # noqa: E402
from parallelplan.parallel import block_plan  # noqa: E402


def test_model_is_causal():
    torch.manual_seed(0)
    m = Model(Cfg()).eval()
    a = torch.randint(0, 128, (1, 16))
    b = a.clone()
    b[0, 10:] = (b[0, 10:] + 1) % 128          # change only the future
    with torch.no_grad():
        la, lb = m(a), m(b)
    assert torch.allclose(la[0, :10], lb[0, :10], atol=1e-6)
    assert not torch.allclose(la[0, 12:], lb[0, 12:])


def test_pipeline_stages_compose_to_full_model():
    torch.manual_seed(0)
    full = Model(Cfg()).eval()
    s0 = Stage(full, ["0", "1"], first=True, last=False)
    s1 = Stage(full, ["2", "3"], first=False, last=True)
    x = torch.randint(0, 128, (2, 16))
    with torch.no_grad():
        assert torch.allclose(s1(s0(x)), full(x), atol=1e-6)
    assert set(dict(s1.named_parameters())) <= set(dict(full.named_parameters()))


def test_sequence_parallel_plan_covers_every_block_linear():
    names = set(block_plan(sp=True))
    assert {"attn.wq", "attn.wk", "attn.wv", "attn.wo", "mlp.w1", "mlp.w3", "mlp.w2"} <= names
    assert {"attn_norm", "mlp_norm"} <= names


def test_recorded_parity_within_tolerance():
    report = json.loads((ROOT / "results" / "parity.json").read_text())
    for mode, r in report.items():
        assert r["params_compared"] == r["params_in_reference"], mode
        assert r["loss_max_abs_diff"] < 1e-4, mode
        assert r["param_max_abs_diff"] < 1e-3, mode


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
