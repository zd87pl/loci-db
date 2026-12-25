"""Download EmbodiedMemory-Bench episodes referenced by a manifest.

Requires ``huggingface_hub``. Dataset license: CC BY-NC 4.0.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def _episode_patterns(manifests: list[Path]) -> list[str]:
    patterns: list[str] = []
    for manifest in manifests:
        with manifest.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                rel = row["source"]["episode_path"].split("Full2554/")[-1]
                patterns.append(os.path.dirname(rel) + "/*")
    return patterns


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        action="append",
        dest="manifests",
        default=[],
        help="Manifest JSONL (repeatable). Defaults to the checked-in dev manifests.",
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("LOCI_EMEM_ROOT", "emem_root"),
        help="Local dataset root (default: $LOCI_EMEM_ROOT or ./emem_root)",
    )
    args = parser.parse_args(argv)

    from huggingface_hub import HfApi, snapshot_download

    here = Path(__file__).resolve().parents[1]
    manifests = [Path(p) for p in args.manifests] or [
        here / "manifests" / "dev.jsonl",
        here / "manifests" / "dev_ext.jsonl",
    ]
    dest = Path(args.data_root) / "benchmark_data" / "EmbodiedMemorizerBench-Full2554"
    snapshot_download(
        "lzLiang/EmbodiedMemoryBench",
        repo_type="dataset",
        allow_patterns=_episode_patterns(manifests),
        local_dir=str(dest),
        max_workers=32,
    )
    print("REV", HfApi().dataset_info("lzLiang/EmbodiedMemoryBench").sha)
    for model in ("Qwen/Qwen3-VL-8B-Instruct", "google/siglip2-so400m-patch14-384"):
        snapshot_download(model, max_workers=16)
        print(model, HfApi().model_info(model).sha)
    print("DOWNLOAD_DONE")


if __name__ == "__main__":
    main()
