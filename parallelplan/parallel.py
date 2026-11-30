"""Declarative parallel plans: tensor parallel (+ optional sequence parallel) via parallelize_module,
then FSDP2 fully_shard over the data-parallel mesh dimension. Pipeline stages are built from the same model."""
import torch
from torch.distributed.fsdp import fully_shard
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.parallel import (ColwiseParallel, RowwiseParallel, SequenceParallel,
                                               parallelize_module)
from torch.distributed.tensor import Shard


def block_plan(sp: bool):
    if not sp:
        return {
            "attn.wq": ColwiseParallel(use_local_output=True),
            "attn.wk": ColwiseParallel(use_local_output=True),
            "attn.wv": ColwiseParallel(use_local_output=True),
            "attn.wo": RowwiseParallel(use_local_output=True),
            "mlp.w1": ColwiseParallel(use_local_output=True),
            "mlp.w3": ColwiseParallel(use_local_output=True),
            "mlp.w2": RowwiseParallel(use_local_output=True),
        }
    # Sequence parallel: residual stream and norms are sharded on the sequence dim between blocks.
    # Stays in DTensor between blocks (no local outputs): residual adds are DTensor + DTensor.
    return {
        "attn_norm": SequenceParallel(),
        "mlp_norm": SequenceParallel(),
        "attn.wq": ColwiseParallel(input_layouts=Shard(1), use_local_output=False),
        "attn.wk": ColwiseParallel(input_layouts=Shard(1), use_local_output=False),
        "attn.wv": ColwiseParallel(input_layouts=Shard(1), use_local_output=False),
        "attn.wo": RowwiseParallel(output_layouts=Shard(1), use_local_output=False),
        "mlp.w1": ColwiseParallel(input_layouts=Shard(1), use_local_output=False),
        "mlp.w3": ColwiseParallel(input_layouts=Shard(1), use_local_output=False),
        "mlp.w2": RowwiseParallel(output_layouts=Shard(1), use_local_output=False),
    }


def apply_tp(model, tp_mesh, sp=False):
    for blk in model.layers.values():
        parallelize_module(blk, tp_mesh, block_plan(sp))
    if sp and hasattr(model, "norm"):
        parallelize_module(model.norm, tp_mesh, SequenceParallel())
    return model


def apply_fsdp(model, dp_mesh):
    for blk in model.layers.values():
        fully_shard(blk, mesh=dp_mesh)
    fully_shard(model, mesh=dp_mesh)
    return model


def full_state(model):
    """Named full (unsharded) parameter tensors, for parity checks."""
    out = {}
    for n, p in model.named_parameters():
        t = p.full_tensor() if isinstance(p, DTensor) else p
        out[n] = t.detach().clone()
    return out
