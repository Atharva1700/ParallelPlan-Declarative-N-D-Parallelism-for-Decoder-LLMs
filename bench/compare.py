"""Parity report: loss trajectories and final full parameters vs the single-process reference."""
import glob
import json
import sys
from pathlib import Path

import torch

RES = Path(__file__).resolve().parent.parent / "results"
ref_loss = json.loads((RES / "losses_ref.json").read_text())
ref = torch.load(RES / "params_ref_all.pt")
report = {}
for mode in ["fsdp", "hsdp", "tp", "tpsp", "pp", "pp3d"]:
    losses = json.loads((RES / f"losses_{mode}.json").read_text())
    files = sorted(glob.glob(str(RES / f"params_{mode}_r*.pt")))
    got = {}
    for f in files:
        for k, v in torch.load(f).items():
            got[k] = v
    diffs = {k: float((got[k].float() - ref[k].float()).abs().max()) for k in ref if k in got}
    report[mode] = {
        "loss_max_abs_diff": max(abs(a - b) for a, b in zip(losses, ref_loss)),
        "params_compared": len(diffs), "params_in_reference": len(ref),
        "param_max_abs_diff": max(diffs.values()),
        "param_worst": max(diffs, key=diffs.get),
    }
    print(mode, report[mode], flush=True)
(RES / "parity.json").write_text(json.dumps(report, indent=2))
