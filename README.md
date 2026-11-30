# ParallelPlan: Declarative N-D Parallelism for Decoder LLMs

A decoder-only Llama-style model trained under declarative parallel layouts on a `DeviceMesh`. The
layouts are tensor parallel (TP), sequence parallel (SP), FSDP2 shard (DP), HSDP (replicate × shard),
and 1F1B pipeline parallel (PP). Every layout is checked against a single-process reference.

## Layout
- `parallelplan/model.py`: Llama-style decoder (RMSNorm, causal attention, SwiGLU; no RoPE). `Stage` is a pipeline slice that keeps full-model parameter names. `seq_scatter` / `seq_gather` are the SP boundary ops.
- `parallelplan/parallel.py`: `block_plan(sp)` is the declarative TP/SP plan (`parallelize_module`). `apply_tp`, then `apply_fsdp` (FSDP2 `fully_shard` per block and at the root). `full_state` gathers full parameters for comparison.
- `bench/run_config.py MODE`: trains 5 AdamW steps. Modes: `ref`, `fsdp`, `hsdp`, `tp`, `tpsp`, `pp`, `pp3d`. Launch multi-rank modes with `torchrun`.
- `bench/compare.py`: loss and parameter parity vs the reference → `results/parity.json`.
- `tests/test_parallelplan.py`: model causality, pipeline stages compose to the full model, SP plan coverage, recorded parity within tolerance.

Layouts (global batch 8, seq 16, 4 layers, dim 64, 4 heads, vocab 128):

| Mode | Mesh | World | What it exercises |
|---|---|---|---|
| ref | – | 1 | single-process reference |
| fsdp | dp=4 | 4 | FSDP2 shard |
| hsdp | dp_replicate=2 × dp_shard=2 | 4 | HSDP |
| tp | dp=2 × tp=2 | 4 | TP + FSDP2 |
| tpsp | dp=2 × tp=2 | 4 | TP + sequence parallel + FSDP2 |
| pp | pp=2 × dp=2 | 4 | 1F1B (2 microbatches) + FSDP2 |
| pp3d | pp=2 × dp=2 × tp=2 | 8 | 1F1B + TP + FSDP2 (3-D) |

## Results (parity vs single-process reference, 5 steps)

| Mode | Max loss diff | Max param diff (39 tensors) |
|---|---|---|
| fsdp | 4.8e-7 | 3.1e-6 |
| hsdp | 4.8e-7 | 3.1e-6 |
| tp | 0.0 | 8.4e-6 |
| tpsp | 0.0 | 8.4e-6 |
| pp | 1.4e-6 | 1.7e-4 |
| pp3d | 1.4e-6 | 1.6e-4 |

Every layout matches the reference loss trajectory and all 39 final parameters. Remaining differences are float32 reduction-order drift, amplified slightly by AdamW. The pipeline layouts show the largest parameter gap, which is expected with two microbatches.

Tests: 4 of 4 pass.

## Substitutions and caveats
- **No GPU and no NCCL.** All distributed runs use gloo on 2 CPU cores, with 4 or 8 processes oversubscribing the cores. Timings mean nothing and are not reported.
- **Explicit causal attention instead of SDPA.** CPU `scaled_dot_product_attention` has no DTensor sharding rule, so the attention uses `matmul` + mask + softmax. The mask makes it causal, and the math is identical.
- **Sequence parallel needed DTensor end to end.** Mixing local and DTensor outputs at block boundaries failed. The SP path keeps DTensor between blocks, and `use_local_output=False` is set explicitly.
- **Pipeline stage 0 infers its input metadata.** A supplied example input with a different stride failed validation. Stage 0 gets no example, and later stages do.
- **Output head and embedding are replicated over TP** (not sharded). Only the transformer blocks use TP.
- **No RoPE, no GQA, no dropout, no activation checkpointing.** The model is deliberately small.
- **HSDP layout** uses one world process group for loss reduction, since every rank holds data. This is the only layout where the reduction group differs from the mesh.
- **The GitHub link is not created here.** The project is delivered as a zip, and I did not push a repo.
