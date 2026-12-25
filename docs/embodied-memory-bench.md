# LOCI v2 on EmbodiedMemory-Bench

This note records a held-out EmbodiedMemory-Bench evaluation of LOCI v2, a structured embodied-memory index that tracks object state, owner habits, interaction failures, and probe-time loops. The evaluation harness lives in [`examples/embodied_memory_bench/`](../examples/embodied_memory_bench/).

<p align="center">
  <img src="assets/loci_v2_emem_benchmark.png" alt="LOCI v2 on EmbodiedMemory-Bench: 43.1% compact success, 52.7% fewer prompt tokens, 30.9 ms retrieval, family breakdown, and the three-step index-to-prompt architecture" width="100%">
</p>

## Headline result

On the clean 188-episode held-out split, with `Qwen/Qwen3-VL-8B-Instruct` in AI2-THOR 5.0.0:

| Arm | Success | Rate | Prompt tokens / episode | Avg retrieval |
|:--|--:|--:|--:|--:|
| `full_context` | 43/188 | 22.9% | 69,209 | 0.0 ms |
| `full_context_guard` | 51/188 | 27.1% | 62,596 | 0.0 ms |
| `loci_v2` | 75/188 | 39.9% | 76,210 | 31.4 ms |
| **`loci_v2_compact`** | **81/188** | **43.1%** | **32,763** | **30.9 ms** |

`loci_v2_compact` uses **52.7% fewer prompt tokens per episode** than `full_context`. Same-pod paired exact two-sided McNemar tests:

- `loci_v2_compact` vs `full_context`: **p = 3.24e-8** (44 wins, 6 losses)
- `loci_v2_compact` vs `full_context_guard`: **p = 2.39e-5** (40 wins, 10 losses)
- `loci_v2` vs `full_context`: **p = 9.43e-7** (38 wins, 6 losses)
- `loci_v2` vs `full_context_guard`: **p = 0.000388** (34 wins, 10 losses)
- `loci_v2_compact` vs `loci_v2`: p = 0.418 (not significant)

All 752 episode-arm runs completed with **0 parse errors** and **0 infrastructure errors**.

## What LOCI v2 stores

The index is built only from observation-time history: RGB-derived notes, pose, the agent's own actions, and environment feedback. It does not read hidden rules, expected actions, or evaluator progress fields.

1. **Object-state tracking.** Latest receptacle, prior locations, and action-confirmed moves overwrite stale VLM notes.
2. **Owner-habit ledger.** Verified corrections outrank noisy routine placements; rejected receptacles stay attached to the habit.
3. **Compact prompt builder.** `loci_v2_compact` drops the raw session log and keeps a budgeted memory block. The compact passive-recall fix re-reads the planner-visible `observation_note` lines that `full_context` already sees.
4. **ProbeGuard.** A retry / loop guard seeded from observed failures. Soft blocks release after progress; locked instances stay blocked. `full_context_guard` uses the same guard with no history leak.

## Methodology

- Benchmark: [EmbodiedMemory-Bench](https://huggingface.co/datasets/lzLiang/EmbodiedMemoryBench) Full-2554, four families (`l2_passive`, `l2_dynamic`, `l2_interaction`, `l3_owner_habit`).
- Split: 12 test episodes that had been inspected offline during the LOCI v2 build were excluded (3 per family), leaving **47 episodes per family = 188** clean held-out episodes. The excluded IDs are in [`excluded_12_test.json`](../examples/embodied_memory_bench/results/excluded_12_test.json).
- Model: a single 8B VLM, `Qwen/Qwen3-VL-8B-Instruct`.
- Pairing: all four arms of an episode ran on the same pod. The 188 episodes were sharded across **4 Runpod RTX PRO 6000 Blackwell** pods.
- Success: `result.task_completed`.
- Prompt tokens: counted over action calls, same definition as the dev ablation.
- Checked-in summaries: [`summary_test_clean_188.json`](../examples/embodied_memory_bench/results/summary_test_clean_188.json), [`summary_ablation.json`](../examples/embodied_memory_bench/results/summary_ablation.json).

## Family breakdown

| Family | `full_context` | `full_context_guard` | `loci_v2` | `loci_v2_compact` |
|:--|--:|--:|--:|--:|
| Passive | 20/47 (42.6%) | 24/47 (51.1%) | 21/47 (44.7%) | 27/47 (57.4%) |
| Dynamic | 10/47 (21.3%) | 11/47 (23.4%) | 18/47 (38.3%) | 20/47 (42.6%) |
| Interaction | 0/47 (0.0%) | 1/47 (2.1%) | 5/47 (10.6%) | 2/47 (4.3%) |
| Owner habit | 13/47 (27.7%) | 15/47 (31.9%) | 31/47 (66.0%) | 32/47 (68.1%) |

The main gains are in **owner habit** and **dynamic tracking**. **Interaction remains near zero across all arms.** Compact vs `full_context` is significant on owner habit (p = 6.60e-5) and dynamic (p = 0.0063); passive is not significant at n = 47 (p = 0.092).

<p align="center">
  <img src="images/embodied_memory_bench_results.png" alt="LOCI v2 EmbodiedMemory-Bench charts: held-out success and token cost, family breakdown, and 60-episode dev ablation" width="100%">
</p>

## Dev ablation

A 60-episode `dev_ext` ablation isolates the three pieces:

| Arm | Success | Tokens / episode |
|:--|--:|--:|
| `full_context` | 19/60 (31.7%) | 67,124 |
| `full_context_guard` | 20/60 (33.3%) | 62,584 |
| `loci_v2_no_guard` | 21/60 (35.0%) | 79,617 |
| `loci_v2` | 27/60 (45.0%) | 71,050 |
| `loci_v2_compact` original | 21/60 (35.0%) | 36,408 |
| `loci_v2_compact` fixed | 26/60 (43.3%) | 34,579 |

The original compact builder dropped passive sightings (`l2_passive` 0/15). The `observation_note` fix restored those sightings (5/15 on this 15-episode passive slice) without putting annotations into the index. Guard + memory together beat either piece alone on this split. These 60 episodes are development data, not the held-out test.

## Caveats

- This is **not** a full 2,554-episode leaderboard submission. It is a clean 188-episode held-out slice after excluding 12 dev-exposed test episodes.
- One model, one simulator version, one decoding setup. Results should not be read as a ranking against the paper's full-set table, which uses different models, memory systems, and the complete episode set.
- Compact vs non-compact LOCI v2 is not a significant success-rate difference on the held-out split; the compact arm's advantage is token cost, with a similar success rate.
- Interaction failures remain largely unsolved.
- The dataset is CC BY-NC 4.0. Live reproduction needs the upstream `emem_bench` package, AI2-THOR 5.0.0, and a served VLM. The unit tests in this repository run offline.

## Reproduce the unit tests

```bash
pip install -e ".[dev]"
pytest tests/test_loci_memory_v2.py tests/test_loci_v2_*.py -v
```

The two offline fixture tests skip unless `examples/embodied_memory_bench/v1/prep` and `raw_dev_episodes` are present.

## Reproduce the figure

```bash
pip install matplotlib
python -m examples.embodied_memory_bench.visualize_results --also-docs
```
