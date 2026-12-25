"""v1 paired evaluation helpers kept for render-parity checks.

Live evaluation uses ``runner_v2``. This module preserves the v1 retrieved-record
renderer so ``runner_v2._render_v1`` can be checked against it.
"""

from __future__ import annotations

from examples.embodied_memory_bench.loci_eval.emem_compat import (
    object_type,
    sanitize_context_feedback,
)


def render(records, labels):
    lines = [
        "Retrieved past observation records "
        "(chronological; frame i matches Historical RGB frame i):"
    ]
    for i, step in enumerate(records, 1):
        tgt = step.get("target")
        lab = (labels or {}).get(tgt) or (object_type(tgt) if isinstance(tgt, str) else "")
        fb = sanitize_context_feedback(step.get("message"), step.get("success"))
        lines.append(
            f"[frame {i}] t={step['t']} room={step['room']} "
            f"action={step.get('action_type')} {lab} "
            f"success={step.get('success')} feedback={fb} | seen: {step.get('note')}"
        )
    return "\n".join(lines)
