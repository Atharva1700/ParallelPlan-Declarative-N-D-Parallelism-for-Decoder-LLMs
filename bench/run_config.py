"""Trains the same seeded model under one parallel layout for STEPS AdamW steps and records the loss
trajectory and final full parameters. Launch with torchrun (see README); `ref` runs single-process.
Usage: python bench/run_config.py MODE   (MODE in ref|fsdp|tp|tpsp|pp|pp3d)"""
import json
import sys
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.pipelining import PipelineStage, Schedule1F1B

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from parallelplan.model import Cfg, Model, Stage  # noqa: E402
from parallelplan.parallel import apply_fsdp, apply_tp, full_state  # noqa: E402

torch.set_num_threads(1)
B, T, STEPS, LR, M = 8, 16, 5, 1e-3, 2   # global batch, seq, steps, lr, microbatches per dp rank
cfg = Cfg()
RES = ROOT / "results"


def batch(step):
    g = torch.Generator().manual_seed(1000 + step)
    seq = torch.randint(0, cfg.vocab, (B, T + 1), generator=g)
    return seq[:, :-1].contiguous(), seq[:, 1:].contiguous()


def build_model():
    torch.manual_seed(0)
    return Model(cfg)


def run_ref():
    m = build_model()
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.0)
    losses = []
    for s in range(STEPS):
        x, y = batch(s)
        loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses, {n: p.detach().clone() for n, p in m.named_parameters()}


def run_flat(mesh, sp):
    if "dp_rep" in mesh.mesh_dim_names:          # HSDP: 2-D (replicate, shard) mesh, all ranks hold data
        dp_mesh = mesh["dp_rep", "dp_shard"]
        dp_group = dist.group.WORLD
        dp_size, r = dp_mesh.size(), dist.get_rank()
    else:
        dp_mesh = mesh["dp"]
        dp_group = dp_mesh.get_group()
        dp_size, r = dp_mesh.size(), dp_mesh.get_local_rank()
    tp_mesh = mesh["tp"] if "tp" in mesh.mesh_dim_names else None
    m = build_model()
    if tp_mesh is not None:
        apply_tp(m, tp_mesh, sp)
    apply_fsdp(m, dp_mesh)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=0.0)
    per = B // dp_size
    losses = []
    for s in range(STEPS):
        x, y = batch(s)
        x, y = x[r * per:(r + 1) * per], y[r * per:(r + 1) * per]
        loss = F.cross_entropy(m(x, sp_mesh=tp_mesh if sp else None).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        g = loss.detach().clone()
        dist.all_reduce(g, op=dist.ReduceOp.AVG, group=dp_group)
        losses.append(g.item())
    return losses, full_state(m)


def run_pp(mesh, tp_on):
    pp_mesh, dp_mesh = mesh["pp"], mesh["dp"]
    tp_mesh = mesh["tp"] if tp_on else None
    pr, n_stages = pp_mesh.get_local_rank(), pp_mesh.size()
    full = build_model()
    keys = [str(i) for i in range(cfg.layers)]
    per_stage = cfg.layers // n_stages
    mine = keys[pr * per_stage:(pr + 1) * per_stage]
    stage_mod = Stage(full, mine, first=pr == 0, last=pr == n_stages - 1)
    if tp_mesh is not None:
        apply_tp(stage_mod, tp_mesh, sp=False)
    apply_fsdp(stage_mod, dp_mesh)
    per = B // dp_mesh.size()
    mbs = per // M
    # Stage 0 receives tokens, not activations, so it infers its metadata on the first forward.
    # Later stages get an activation example so their receive buffers can be allocated.
    example = None if pr == 0 else torch.zeros(mbs, T, cfg.dim)
    stage = PipelineStage(stage_mod, pr, n_stages, device=torch.device("cpu"),
                          input_args=None if example is None else (example,), group=pp_mesh.get_group())
    loss_fn = lambda out, tgt: F.cross_entropy(out.flatten(0, 1), tgt.flatten()) / M  # noqa: E731
    sched = Schedule1F1B(stage, n_microbatches=M, loss_fn=loss_fn)
    opt = torch.optim.AdamW(stage_mod.parameters(), lr=LR, weight_decay=0.0)
    r = dp_mesh.get_local_rank()
    losses = []
    for s in range(STEPS):
        x, y = batch(s)
        x, y = x[r * per:(r + 1) * per], y[r * per:(r + 1) * per]
        opt.zero_grad()
        if pr == 0:
            sched.step(x)
        elif pr == n_stages - 1:
            out = []
            sched.step(target=y, losses=out)
            g = torch.stack([l.detach() for l in out]).sum().reshape(1)
            dist.all_reduce(g, op=dist.ReduceOp.AVG, group=dp_mesh.get_group())
            losses.append(g.item())
        else:
            sched.step()
        opt.step()
    return losses, full_state(stage_mod)


def save(mode, losses, state, rank_tag):
    RES.mkdir(exist_ok=True)
    torch.save(state, RES / f"params_{mode}_{rank_tag}.pt")
    if losses is not None:
        (RES / f"losses_{mode}.json").write_text(json.dumps(losses))


def main():
    mode = sys.argv[1]
    if mode == "ref":
        losses, state = run_ref()
        save("ref", losses, state, "all")
        print("ref", [round(x, 6) for x in losses], flush=True)
        return
    dist.init_process_group("gloo")
    world = dist.get_world_size()
    layouts = {
        "fsdp": (("dp",), (world,), False),
        "tp": (("dp", "tp"), (world // 2, 2), False),
        "tpsp": (("dp", "tp"), (world // 2, 2), True),
        "pp": (("pp", "dp"), (2, world // 2), False),
        "pp3d": (("pp", "dp", "tp"), (2, 2, 2), False),
        "hsdp": (("dp_rep", "dp_shard"), (2, 2), False),
    }
    names, shape, sp = layouts[mode]
    mesh = init_device_mesh("cpu", shape, mesh_dim_names=names)
    rank = dist.get_rank()
    if mode == "hsdp":
        # every rank is a data-parallel rank; report from rank 0
        is_last = True
        dp0_tp0 = rank == 0
    if mode.startswith("pp"):
        losses, state = run_pp(mesh, tp_on=(mode == "pp3d"))
        is_last = mesh["pp"].get_local_rank() == mesh["pp"].size() - 1
    else:
        losses, state = run_flat(mesh, sp)
        is_last = True
    dp0_tp0 = (("dp" not in names) or mesh["dp"].get_local_rank() == 0) and (
        "tp" not in names or mesh["tp"].get_local_rank() == 0)
    if dp0_tp0:
        save(mode, None, state, f"r{rank}")
    if is_last and dp0_tp0 and losses:
        (RES / f"losses_{mode}.json").write_text(json.dumps(losses))
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
