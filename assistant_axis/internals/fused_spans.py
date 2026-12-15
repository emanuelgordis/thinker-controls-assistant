"""Small, hook-friendly span reductions for fused activation extraction.

The reduction plan is built before the model forward.  A layer hook can then
reduce its transient ``(batch, sequence, hidden)`` output directly into a
``(kind, batch, hidden)`` buffer without retaining the full layer output.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch


SpanBounds = Optional[Tuple[int, int]]


@dataclass(frozen=True)
class SpanReductionPlan:
    """Clipped span bounds and token counts, indexed by kind then conversation."""

    kinds: Tuple[str, ...]
    bounds: Tuple[Tuple[SpanBounds, ...], ...]
    n_tokens: Tuple[Tuple[Optional[int], ...], ...]
    total_conversations: int


def build_span_reduction_plan(
    spans_by_kind: Mapping[str, Sequence[dict]],
    kinds: Sequence[str],
    truncated_lengths: Sequence[int],
) -> SpanReductionPlan:
    """Build the exact clipping/skipping plan used by ``SpanMapper.map_spans``.

    The activation pipeline has at most one span of a given kind per
    conversation.  For robustness, if more are supplied, this selects the
    first valid span in ``turn`` order, matching the caller's use of element
    zero from ``SpanMapper.map_spans``.
    """
    kinds = tuple(kinds)
    total_conversations = len(truncated_lengths)
    all_bounds: List[Tuple[SpanBounds, ...]] = []
    all_n_tokens: List[Tuple[Optional[int], ...]] = []

    for kind in kinds:
        grouped: Dict[int, List[dict]] = {}
        for span in spans_by_kind.get(kind, ()):
            conv_id = span["conversation_id"]
            if not 0 <= conv_id < total_conversations:
                raise IndexError(
                    f"span conversation_id {conv_id} is outside batch size "
                    f"{total_conversations}"
                )
            start = span["start"]
            end = span["end"]
            if start < 0 or end < 0:
                raise ValueError(
                    f"span bounds must be nonnegative, got start={start}, end={end}"
                )
            if end < start:
                raise ValueError(
                    f"span end must not precede start, got start={start}, end={end}"
                )
            grouped.setdefault(conv_id, []).append(span)

        kind_bounds: List[SpanBounds] = [None] * total_conversations
        kind_n_tokens: List[Optional[int]] = [None] * total_conversations
        for conv_id, spans in grouped.items():
            for span in sorted(spans, key=lambda item: item["turn"]):
                start = span["start"]
                actual_length = truncated_lengths[conv_id]
                if start >= actual_length:
                    continue
                end = min(span["end"], actual_length)
                if start >= end:
                    continue
                kind_bounds[conv_id] = (start, end)
                # Keep this formula in lockstep with pipeline/2_activations.py.
                kind_n_tokens[conv_id] = max(
                    0, min(span["end"], actual_length) - span["start"]
                )
                break

        all_bounds.append(tuple(kind_bounds))
        all_n_tokens.append(tuple(kind_n_tokens))

    return SpanReductionPlan(
        kinds=kinds,
        bounds=tuple(all_bounds),
        n_tokens=tuple(all_n_tokens),
        total_conversations=total_conversations,
    )


def reduce_layer_spans(
    layer_activations: torch.Tensor,
    plan: SpanReductionPlan,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reduce one transient model layer into per-kind, per-conversation means.

    ``layer_activations`` has shape ``(batch, sequence, hidden)`` and must be
    bf16.  Each selected span -- not the full layer output -- is copied to CPU
    and reduced there with the same shape and operation order as
    ``SpanMapper.map_spans``.  Invalid/absent slots are zeroed and identified
    by ``plan.bounds`` rather than by their contents.
    """
    if layer_activations.ndim != 3:
        raise ValueError(
            "layer_activations must have shape (batch, sequence, hidden), got "
            f"{tuple(layer_activations.shape)}"
        )
    if layer_activations.dtype != torch.bfloat16:
        raise TypeError(
            "fused span reduction requires bf16 layer activations to match the "
            f"sequential cast-before-mean path, got {layer_activations.dtype}"
        )

    batch_size, _, hidden_size = layer_activations.shape
    if batch_size != plan.total_conversations:
        raise ValueError(
            f"activation batch size {batch_size} does not match span plan "
            f"size {plan.total_conversations}"
        )

    expected_shape = (len(plan.kinds), batch_size, hidden_size)
    if out is None:
        out = torch.zeros(
            expected_shape,
            dtype=layer_activations.dtype,
            device="cpu",
        )
    elif tuple(out.shape) != expected_shape:
        raise ValueError(f"out must have shape {expected_shape}, got {tuple(out.shape)}")
    elif out.device.type != "cpu":
        raise ValueError(f"out must be on CPU, got {out.device}")
    elif out.dtype != torch.bfloat16:
        raise TypeError(f"out must have dtype torch.bfloat16, got {out.dtype}")
    else:
        out.zero_()

    for kind_idx, kind_bounds in enumerate(plan.bounds):
        for conv_id, bounds in enumerate(kind_bounds):
            if bounds is None:
                continue
            start, end = bounds
            # Preserve the sequential reducer's (layers, tokens, hidden) shape
            # with a singleton layer dimension.  Only this span slice crosses
            # to CPU; the full transient layer output remains on its device.
            span_activations = (
                layer_activations[conv_id : conv_id + 1, start:end, :]
                .detach()
                .to(device="cpu")
            )
            if end - start == 1:
                mean_activation = span_activations.squeeze(1)
            else:
                mean_activation = span_activations.mean(dim=1)
            out[kind_idx, conv_id].copy_(mean_activation.squeeze(0))

    return out
