# EmbodiedMemory-Bench × LOCI v2

<p align="center">
  <img src="../../docs/assets/loci_v2_emem_benchmark.png" alt="LOCI v2 on EmbodiedMemory-Bench: held-out success, token cost, family breakdown, and architecture" width="100%">
</p>

Structured embodied-memory index and evaluation harness for [EmbodiedMemory-Bench](https://huggingface.co/datasets/lzLiang/EmbodiedMemoryBench).

LOCI v2 tracks object state, owner habits, and interaction failures from observation-time history, then builds either a full or compact memory block for a VLM planner. `ProbeGuard` blocks repeated failed interactions and navigation loops using only probe-time feedback.

Verified clean held-out numbers and caveats: [`docs/embodied-memory-bench.md`](../../docs/embodied-memory-bench.md).

## Layout

| Path | Role |
|:--|:--|
| [`loci_eval/loci_memory_v2.py`](loci_eval/loci_memory_v2.py) | Structured index, compact prompt builder, `ProbeGuard` |
| [`loci_eval/prep_v2.py`](loci_eval/prep_v2.py) | Offline note + SigLIP2 prep (GPU / VLM required) |
| [`loci_eval/runner_v2.py`](loci_eval/runner_v2.py) | Paired arm runner |
| [`loci_eval/emem_compat.py`](loci_eval/emem_compat.py) | Upstream `emem_bench` re-exports, with an offline fallback for unit tests |
| [`results/`](results/) | Checked-in clean 188-episode test summary and 60-episode dev ablation |
| [`manifests/`](manifests/) | Dev manifests used during the build |

Ad-hoc pod scripts (`vk.sh`, `restart_vllm.sh`, `gitdl.sh`, `start.sh`) are omitted. Point `--data-root`, `--prep-dir`, and `--out` at local directories.

## Offline tests

```bash
pip install -e ".[dev]"
pytest tests/test_loci_memory_v2.py tests/test_loci_v2_*.py -v
```

## Live evaluation

Live runs need the upstream EmbodiedMemory-Bench package from [ZJU-OmniAI/Embodied-Omni](https://github.com/ZJU-OmniAI/Embodied-Omni) (`emem_bench`), AI2-THOR 5.0.0, the CC BY-NC 4.0 dataset, and a served VLM.

```bash
python -m examples.embodied_memory_bench.loci_eval.download --data-root emem_root
python -m examples.embodied_memory_bench.loci_eval.prep_v2 \
  --episodes examples/embodied_memory_bench/manifests/dev_ext.jsonl \
  --data-root emem_root --out prep_v2
python -m examples.embodied_memory_bench.loci_eval.runner_v2 \
  --episodes examples/embodied_memory_bench/manifests/dev_ext.jsonl \
  --data-root emem_root --prep-v2-dir prep_v2 --out results_live \
  --arms full_context,full_context_guard,loci_v2,loci_v2_compact
```

## Figure

```bash
python -m examples.embodied_memory_bench.visualize_results --also-docs
```
