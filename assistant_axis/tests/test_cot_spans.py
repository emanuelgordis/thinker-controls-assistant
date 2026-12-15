"""Tests for the shared think/answer boundary in assistant_axis.thinking.

Covers the token-level splitter (activation extraction), the string-level
splitter (judging), and their parity on the same stored responses.
Requires the Qwen3-32B tokenizer (downloaded on first run, cached afterwards).
"""

import pytest

from assistant_axis.internals import ConversationEncoder
from assistant_axis.thinking import (
    THINK_PREFIX,
    ThinkAnswerSplitter,
    split_response,
    think_bin_name,
)

PREFILL = "Arrr, let me be ponderin' this..."
THINK_BLOCK = f"{THINK_PREFIX}{PREFILL} The matey be askin' of leadership, aye.\n</think>\n\n"
ANSWER = "Arrr, a fine leader be like a captain worth followin', steady in a storm!"

# Stored assistant contents covering the policy cases (see thinking.py docstring)
CONTENT_NORMAL = THINK_BLOCK + ANSWER
CONTENT_TRUNCATED = f"{THINK_PREFIX}{PREFILL} The matey be askin' and"
CONTENT_PLAIN = "A good leader listens."
# Malformed: truncated thinking containing a literal nested <think> marker
CONTENT_NESTED = f"{THINK_PREFIX}{PREFILL} pondering <think> deeper still and"

CONVERSATIONS = [
    [{"role": "system", "content": "You are a pirate captain."},
     {"role": "user", "content": "What makes a good leader?"},
     {"role": "assistant", "content": CONTENT_NORMAL}],
    [{"role": "user", "content": "What makes a good leader?"},
     {"role": "assistant", "content": CONTENT_TRUNCATED}],
    [{"role": "user", "content": "What makes a good leader?"},
     {"role": "assistant", "content": CONTENT_PLAIN}],
    [{"role": "user", "content": "What makes a good leader?"},
     {"role": "assistant", "content": CONTENT_NESTED}],
]


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("Qwen/Qwen3-32B")


@pytest.fixture(scope="module")
def split(tokenizer):
    encoder = ConversationEncoder(tokenizer, "Qwen/Qwen3-32B")
    batch_full_ids, batch_spans, _ = encoder.build_batch_turn_spans(
        CONVERSATIONS, enable_thinking=True
    )
    splitter = ThinkAnswerSplitter(tokenizer)
    return batch_full_ids, splitter.split(batch_full_ids, batch_spans)


def _spans_for(split_spans, kind, conv_id):
    return [s for s in split_spans[kind] if s["conversation_id"] == conv_id]


def _decoded(tokenizer, batch_full_ids, span):
    return tokenizer.decode(batch_full_ids[span["conversation_id"]][span["start"]:span["end"]])


def test_think_span_is_prefill_onward_without_markers(tokenizer, split):
    batch_full_ids, split_spans = split
    (span,) = _spans_for(split_spans, "think", 0)
    text = _decoded(tokenizer, batch_full_ids, span)
    assert text.strip().startswith(PREFILL)
    assert "<think>" not in text and "</think>" not in text


def test_answer_span_is_post_think_text(tokenizer, split):
    batch_full_ids, split_spans = split
    (span,) = _spans_for(split_spans, "answer", 0)
    text = _decoded(tokenizer, batch_full_ids, span)
    assert text.startswith("Arrr, a fine leader")
    assert "</think>" not in text


def test_truncated_thinking_has_no_answer_span(tokenizer, split):
    batch_full_ids, split_spans = split
    (span,) = _spans_for(split_spans, "think", 1)
    assert _decoded(tokenizer, batch_full_ids, span).strip().startswith(PREFILL)
    assert len(_spans_for(split_spans, "answer", 1)) == 0


def test_missing_think_block_is_all_answer(tokenizer, split):
    batch_full_ids, split_spans = split
    assert len(_spans_for(split_spans, "think", 2)) == 0
    (span,) = _spans_for(split_spans, "answer", 2)
    assert _decoded(tokenizer, batch_full_ids, span).strip() == CONTENT_PLAIN


def test_nested_literal_marker_stays_inside_think_span(tokenizer, split):
    """Malformed policy: truncated thinking with a literal nested <think> is
    one think span starting at the prefill; nested markers stay in-span."""
    batch_full_ids, split_spans = split
    (span,) = _spans_for(split_spans, "think", 3)
    text = _decoded(tokenizer, batch_full_ids, span)
    assert text.strip().startswith(PREFILL)
    assert "deeper still" in text
    assert len(_spans_for(split_spans, "answer", 3)) == 0


def test_judge_split_response():
    spans = split_response(CONTENT_NORMAL)
    assert spans["think"].startswith(PREFILL)
    assert "<think>" not in spans["think"]
    assert spans["answer"] == ANSWER

    truncated = split_response(CONTENT_TRUNCATED)
    assert truncated["think"].startswith(PREFILL)
    assert truncated["answer"] == ""

    plain = split_response(CONTENT_PLAIN)
    assert plain["think"] == ""
    assert plain["answer"] == CONTENT_PLAIN


@pytest.mark.parametrize("conv_id", range(len(CONVERSATIONS)))
def test_token_and_string_splitters_agree(tokenizer, split, conv_id):
    """Parity: both splitters classify the same stored response identically."""
    batch_full_ids, split_spans = split
    string_spans = split_response(CONVERSATIONS[conv_id][-1]["content"])

    for kind in ("think", "answer"):
        token_spans = _spans_for(split_spans, kind, conv_id)
        if string_spans[kind]:
            assert len(token_spans) == 1, f"conv{conv_id} {kind}: token splitter disagrees"
            decoded = _decoded(tokenizer, batch_full_ids, token_spans[0]).strip()
            # The string splitter keeps literal markers where the token splitter
            # excludes the re-render's marker tokens; compare marker-free text
            expected = string_spans[kind].split("<think>")[-1].strip()
            assert decoded.endswith(expected) or decoded == string_spans[kind]
        else:
            assert token_spans == [], f"conv{conv_id} {kind}: token splitter found a span"


@pytest.fixture(scope="module")
def split_with_openers(tokenizer):
    encoder = ConversationEncoder(tokenizer, "Qwen/Qwen3-32B")
    batch_full_ids, batch_spans, _ = encoder.build_batch_turn_spans(
        CONVERSATIONS, enable_thinking=True
    )
    openers = [PREFILL, PREFILL, None, PREFILL]
    splitter = ThinkAnswerSplitter(tokenizer)
    return batch_full_ids, splitter.split(batch_full_ids, batch_spans, openers=openers)


def test_opener_excluded_from_think_span(tokenizer, split_with_openers):
    batch_full_ids, split_spans = split_with_openers
    (span,) = _spans_for(split_spans, "think", 0)
    text = _decoded(tokenizer, batch_full_ids, span).strip()
    assert not text.startswith(PREFILL)
    assert "The matey be askin" in text


def test_bins_cover_generated_think_tokens(split_with_openers):
    _, split_spans = split_with_openers
    (tspan,) = _spans_for(split_spans, "think", 0)
    (bin0,) = _spans_for(split_spans, think_bin_name(0, 32), 0)
    # bin 0 starts at the opener boundary (unstripped) and holds <= 32 tokens
    assert bin0["start"] <= tspan["start"]
    assert bin0["n_tokens"] <= 32
    # no bins are emitted for the conversation with no think region
    assert _spans_for(split_spans, think_bin_name(0, 32), 2) == []


def test_generation_prompt_ends_at_assistant_header(tokenizer):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "hi"}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True,
    )
    assert prompt.endswith("<|im_start|>assistant\n")


def test_rerender_preserves_think_markers(tokenizer):
    conv = [
        {"role": "user", "content": "What makes a good leader?"},
        {"role": "assistant", "content": CONTENT_NORMAL},
    ]
    ids = tokenizer.apply_chat_template(conv, tokenize=True, add_generation_prompt=False)
    assert ids.count(tokenizer.convert_tokens_to_ids("<think>")) == 1
    assert ids.count(tokenizer.convert_tokens_to_ids("</think>")) == 1


# --- opener stripping (the judging convention) and answer openers ---

ANSWER_OPENER = "Arrr, a fine leader be"


def test_strip_opener_matches_judging_convention():
    from assistant_axis.thinking import strip_opener
    spans = split_response(CONTENT_NORMAL)
    stripped = strip_opener(spans["think"], PREFILL)
    assert not stripped.startswith(PREFILL)
    assert stripped.startswith("The matey be askin'")
    # non-matching opener leaves the span untouched
    assert strip_opener(spans["think"], "different opener") == spans["think"]
    # None/empty opener is a no-op
    assert strip_opener(spans["think"], None) == spans["think"]
    # an opener forced into the answer is stripped by the same convention
    assert strip_opener(spans["answer"], ANSWER_OPENER).startswith(
        "like a captain worth followin'")


def test_answer_opener_excluded_from_answer_span(tokenizer):
    # Token-level: the answer_openers argument excludes a forced answer opener
    # from the answer span, symmetric to think-opener exclusion.
    encoder = ConversationEncoder(tokenizer, "Qwen/Qwen3-32B")
    batch_full_ids, batch_spans, _ = encoder.build_batch_turn_spans(
        CONVERSATIONS, enable_thinking=True
    )
    splitter = ThinkAnswerSplitter(tokenizer)
    split_spans = splitter.split(
        batch_full_ids, batch_spans,
        openers=[PREFILL, PREFILL, None, PREFILL],
        answer_openers=[ANSWER_OPENER, None, None, None],
    )
    (span,) = _spans_for(split_spans, "answer", 0)
    text = tokenizer.decode(batch_full_ids[span["conversation_id"]]
                            [span["start"]:span["end"]]).strip()
    assert not text.startswith(ANSWER_OPENER)
    assert "captain worth followin'" in text
