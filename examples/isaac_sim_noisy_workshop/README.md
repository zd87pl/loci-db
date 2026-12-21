# Isaac Sim noisy workshop: DINOv2 + LOCI VLM gating

A reproducible 50-second NVIDIA Isaac Sim 6.2 RTX workshop in which a Unitree G1
humanoid inspects four workstations under lighting storms, passing workers, and
camera jitter. Two real object events happen late in the clip: a battery pack
moves from station A to C, then a calibration module appears at station D.

The recorded run compares three wakeup policies on the same egocentric frames:

| Policy | VLM wakeups | False wakeups (phases 1–3) | Relocations caught |
|:--|--:|--:|--:|
| Naive frame diff | 40 | 25 | 2/2 |
| Raw DINOv2 cosine | 16 | 4 | 2/2 |
| DINOv2 + LOCI (`AnchorMemory` + `NoveltyVLMGate`) | **2** | **0** | **2/2** |

Those figures are copied from the checked-in
[`benchmark_summary.json`](benchmark_summary.json). The recorded run used
`loci-stdb` 0.5.0, encoder `vit_small_patch14_dinov2.lvd142m`, and an NVIDIA
GeForce RTX 5090 (32 GB). A "VLM call" here is a gate wakeup, not a live VLM
API request.

## Inspect the recorded summary

No GPU or Isaac Sim install is required:

```bash
python -m json.tool examples/isaac_sim_noisy_workshop/benchmark_summary.json
```

The two LOCI wakeups in that file are the station C relocation at `t=39.93 s`
and the station D appearance at `t=44.40 s`.

## Re-run the simulation

This path needs Isaac Sim 6.2 / Isaac Lab, a CUDA GPU, `timm`, `torch`,
`imageio-ffmpeg`, and `loci-stdb`:

```bash
pip install loci-stdb timm torch imageio-ffmpeg pillow
python examples/isaac_sim_noisy_workshop/run_noisy_workshop.py
```

Preview four diagnostic keyframes without the full 50 s encode:

```bash
python examples/isaac_sim_noisy_workshop/run_noisy_workshop.py --preview
```

Outputs land in `examples/isaac_sim_noisy_workshop/output/` by default
(`--out-dir` overrides). A full run writes overview / ego MP4s, DINOv2
embeddings, `telemetry.json`, and a fresh `benchmark_summary.json`.

The first five seconds are a clean baseline pass. Phases 1–3 then add lighting
noise, workers, and pose jitter with **no** object relocation. LOCI is scored
on whether it stays quiet through that noise and still wakes on the two real
events after `t=34 s`.
