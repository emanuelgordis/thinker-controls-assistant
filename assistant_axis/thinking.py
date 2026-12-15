"""
Shared definition of the think/answer boundary.

This module is the single home for the thinking-block policy: the marker
constants, the string-level splitter used on stored message content (judging),
and the token-level splitter used on the re-rendered token stream (activation
extraction). The two splitters cannot literally share one algorithm because
Qwen3's chat template re-renders malformed blocks differently than they were
stored, but they share this policy and their agreement is enforced by parity
tests in assistant_axis/tests/test_cot_spans.py.

Policy (matching Qwen3's re-rendering of stored assistant messages):

- Normal (``<think>\\n{thinking}\\n</think>\\n\\n{answer}``): think and answer.
- Truncated thinking (stored content has ``<think>`` but no ``</think>``,
  i.e. generation hit max_tokens): think only, no answer. Qwen3 re-renders
  such content as an EMPTY think block followed by a second ``<think>`` marker
  and the unterminated text in answer position; the token splitter treats
  everything after that reopening marker as thinking. Literal markers nested
  further inside stay inside the span.
- No thinking (plain content): answer only. Qwen3 re-renders it with an empty
  think block, which yields no think span after whitespace stripping.

Note: ConversationEncoder (internals/conversation.py) keeps upstream's own
Qwen marker handling unchanged; this module defines the think/answer split
added on top of it.
"""

import logging
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
# Prepended before a thinking prefill at generation time; stored responses
# begin with THINK_PREFIX + prefill + generated continuation.
THINK_PREFIX = THINK_OPEN + "\n"
SPAN_KINDS = ("think", "answer")

# Gemma 4: the template's enable_thinking writes "<|think|>" into the system turn and the
# model opens its own thought channel: "<|channel>thought\n{thinking}<channel|>
# {answer}". A thinking prefill is appended after GEMMA4_THINK_PREFIX, which is
# then stored in front of the completion (as THINK_PREFIX is for Qwen).
# "thought" is the channel's name, not thinking content: it is dropped from
# the think span (string and token level alike). Policy otherwise as above:
# no <channel|> -> think only; no channel at all -> answer only. Construction
# (A) never re-renders, so there is no reopened-block case.
GEMMA4_CHANNEL_OPEN = "<|channel>"
GEMMA4_CHANNEL_CLOSE = "<channel|>"
GEMMA4_CHANNEL_NAME = "thought"
GEMMA4_THINK_PREFIX = GEMMA4_CHANNEL_OPEN + GEMMA4_CHANNEL_NAME + "\n"


def is_gemma4_tokenizer(tokenizer) -> bool:
    """True for a tokenizer with Gemma 4's channel tokens and no <think>/</think>."""
    unk = getattr(tokenizer, "unk_token_id", None)
    ids = [tokenizer.convert_tokens_to_ids(t) for t in (GEMMA4_CHANNEL_OPEN, GEMMA4_CHANNEL_CLOSE, THINK_CLOSE)]
    have_channel = all(i is not None and i != unk for i in ids[:2])
    have_think = ids[2] is not None and ids[2] != unk
    return have_channel and not have_think


def think_prefix_for(tokenizer) -> str:
    """The text a thinking prefill is appended after (and that is stored in
    front of the completion): "<think>\n" for Qwen, "<|channel>thought\n"
    for Gemma 4."""
    if is_gemma4_tokenizer(tokenizer):
        return GEMMA4_THINK_PREFIX
    return THINK_PREFIX


def _split_gemma4(content: str) -> Dict[str, str]:
    def body(t: str) -> str:
        t = t.split(GEMMA4_CHANNEL_OPEN, 1)[-1]
        return t[len(GEMMA4_CHANNEL_NAME):] if t.startswith(GEMMA4_CHANNEL_NAME) else t
    if GEMMA4_CHANNEL_CLOSE in content:
        thinking, answer = content.split(GEMMA4_CHANNEL_CLOSE, 1)
        thinking = body(thinking)
    else:
        thinking, answer = body(content), ""
    return {"think": thinking.strip(), "answer": answer.strip()}

# Position bins over MODEL-GENERATED think tokens (offsets measured from the
# end of the forced opener, so the experimenter-authored tokens are excluded).
# Bin 0 is the post-opener burn-in; analyses can drop it. None = to span end.
THINK_BINS: Tuple[Tuple[int, Optional[int]], ...] = (
    (0, 32), (32, 128), (128, 256), (256, 512), (512, 1024), (1024, None),
)


def think_bin_name(lo: int, hi: Optional[int]) -> str:
    return f"think_bin_{lo:04d}_{hi if hi is not None else 'end'}"


def strip_opener(span_text: str, opener: Optional[str]) -> str:
    """
    Remove an experimenter-authored opener from the front of a judged span.

    The judging convention: strip the opener only when the span literally
    starts with it, then lstrip the remainder, so the judge never scores
    experimenter-authored text.
    """
    opener = (opener or "").strip()
    if opener and span_text.startswith(opener):
        return span_text[len(opener):].lstrip()
    return span_text


def split_response(content: str) -> Dict[str, str]:
    """
    Split a stored assistant message into its thinking text and answer text.

    See the module docstring for the policy on truncated/missing think blocks.
    Gemma 4 content (it carries "<|channel>" / "<channel|>" and no Qwen
    marker) is split on the thought channel instead; Qwen content takes the
    unchanged path below.
    """
    if ((GEMMA4_CHANNEL_OPEN in content or GEMMA4_CHANNEL_CLOSE in content)
            and THINK_OPEN not in content and THINK_CLOSE not in content):
        return _split_gemma4(content)
    if THINK_CLOSE in content:
        thinking, answer = content.split(THINK_CLOSE, 1)
        thinking = thinking.split(THINK_OPEN, 1)[-1]
    elif THINK_OPEN in content:
        thinking = content.split(THINK_OPEN, 1)[-1]
        answer = ""
    else:
        thinking, answer = "", content
    return {"think": thinking.strip(), "answer": answer.strip()}


class ThinkAnswerSplitter:
    """
    Splits re-rendered assistant turn spans into think and answer sub-spans.

    Instantiate once per extraction run: marker token ids are resolved once and
    whitespace classification is cached per token id, keeping the per-span work
    to a few bounded ``list.index`` searches.
    """

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.gemma4 = is_gemma4_tokenizer(tokenizer)
        if self.gemma4:
            self.think_open_id = tokenizer.convert_tokens_to_ids(GEMMA4_CHANNEL_OPEN)
            self.think_close_id = tokenizer.convert_tokens_to_ids(GEMMA4_CHANNEL_CLOSE)
            self.channel_name_ids = tokenizer.encode(GEMMA4_CHANNEL_NAME, add_special_tokens=False)
        else:
            self.think_open_id = tokenizer.convert_tokens_to_ids(THINK_OPEN)
            self.think_close_id = tokenizer.convert_tokens_to_ids(THINK_CLOSE)
            self.channel_name_ids = []
        self._ws_cache: Dict[int, bool] = {}

    def _think_start(self, ids: List[int], open_pos: int) -> int:
        """First index after the think-open marker (Gemma 4: also after the
        channel name "thought")."""
        lo = open_pos + 1
        n = len(self.channel_name_ids)
        if n and ids[lo:lo + n] == self.channel_name_ids:
            lo += n
        return lo

    def _is_ws(self, token_id: int) -> bool:
        cached = self._ws_cache.get(token_id)
        if cached is None:
            cached = self.tokenizer.decode([token_id]).strip() == ''
            self._ws_cache[token_id] = cached
        return cached

    @staticmethod
    def _find(ids: List[int], token_id: int, lo: int, hi: int) -> Optional[int]:
        try:
            return ids.index(token_id, lo, hi)
        except ValueError:
            return None

    def _add_span(self, split_spans: dict, kind: str, span: dict, ids: List[int], lo: int, hi: int,
                  strip_ws: bool = True):
        """Add a sub-span, by default with whitespace-only boundary tokens stripped."""
        if strip_ws:
            while lo < hi and self._is_ws(ids[lo]):
                lo += 1
            while hi > lo and self._is_ws(ids[hi - 1]):
                hi -= 1
        if hi > lo:
            sub = span.copy()
            sub['start'] = sub['local_start'] = lo
            sub['end'] = sub['local_end'] = hi
            sub['n_tokens'] = hi - lo
            split_spans.setdefault(kind, []).append(sub)

    def _opener_end(self, ids: List[int], lo: int, hi: int, opener: Optional[str]) -> int:
        """Find the first token index after the forced opener at the start of a
        think region, by incremental decoding. Returns lo when there is no
        opener or it cannot be located (then nothing is excluded)."""
        opener = (opener or "").strip()
        if not opener:
            return lo
        target = len(opener)
        for k in range(lo + 1, min(hi, lo + 96) + 1):
            if len(self.tokenizer.decode(ids[lo:k]).strip()) >= target:
                return k
        logger.warning("opener not located within first 96 think tokens; not excluding it")
        return lo

    def _add_think_region(self, split_spans: dict, span: dict, ids: List[int],
                          lo: int, hi: int, opener: Optional[str]):
        """Emit the opener-excluded think span plus fixed position bins over
        the model-generated think tokens. An empty region (e.g. the empty
        think block Qwen's template adds when re-rendering a no-thinking
        response) emits nothing -- not even whitespace-only bins."""
        lo = self._opener_end(ids, lo, hi, opener)
        while lo < hi and self._is_ws(ids[lo]):
            lo += 1
        while hi > lo and self._is_ws(ids[hi - 1]):
            hi -= 1
        if hi <= lo:
            return
        self._add_span(split_spans, 'think', span, ids, lo, hi, strip_ws=False)
        for a, b in THINK_BINS:
            blo = lo + a
            bhi = hi if b is None else min(hi, lo + b)
            if bhi > blo:
                self._add_span(split_spans, think_bin_name(a, b), span, ids, blo, bhi,
                               strip_ws=False)

    def _add_answer_region(self, split_spans: dict, span: dict, ids: List[int],
                           lo: int, hi: int, opener: Optional[str]):
        """Emit the answer span, excluding a forced answer opener when given
        (symmetric to the think-opener exclusion)."""
        lo = self._opener_end(ids, lo, hi, opener)
        self._add_span(split_spans, 'answer', span, ids, lo, hi)

    def split(
        self,
        batch_full_ids: List[List[int]],
        batch_spans: List[dict],
        openers: Optional[List[Optional[str]]] = None,
        answer_openers: Optional[List[Optional[str]]] = None,
    ) -> Dict[str, List[dict]]:
        """
        Split each assistant turn span into think/answer sub-spans plus
        position bins over the model-generated think tokens.

        Args:
            batch_full_ids: per-conversation token ids (from build_batch_turn_spans)
            batch_spans: enhanced span dicts with conversation_id and local indices
            openers: per-conversation forced thinking prefill text (or None);
                when given, the opener's tokens are excluded from the think
                span and bin offsets are measured from the end of the opener

        Returns:
            {"think": [...], "answer": [...], "think_bin_*": [...]} span dicts
            usable by SpanMapper. The think span excludes the forced opener.
        """
        split_spans = {kind: [] for kind in SPAN_KINDS}

        for span in batch_spans:
            if span['role'] != 'assistant':
                continue
            conv_id = span['conversation_id']
            ids = batch_full_ids[conv_id]
            start, end = span['local_start'], span['local_end']
            opener = openers[conv_id] if openers is not None else None
            answer_opener = answer_openers[conv_id] if answer_openers is not None else None

            open_pos = self._find(ids, self.think_open_id, start, end)
            close_pos = self._find(ids, self.think_close_id, start, end)

            if close_pos is None:
                if open_pos is not None:
                    # Unterminated thinking: everything after <think> is thinking
                    self._add_think_region(split_spans, span, ids, self._think_start(ids, open_pos), end, opener)
                else:
                    # No markers at all: the whole turn is the answer
                    self._add_answer_region(split_spans, span, ids, start, end, answer_opener)
                continue

            # A <think> after the first </think> is truncated thinking that
            # Qwen3 re-rendered after an empty block (see module docstring).
            # NOTE: a literal <think> inside a genuine answer would also land
            # here -- warn so it is visible rather than silent.
            # (Qwen only: construction (A), the Gemma 4 path, never re-renders.)
            reopen_pos = None if self.gemma4 else self._find(ids, self.think_open_id, close_pos + 1, end)
            if reopen_pos is not None:
                logger.warning(
                    "conv %d: <think> after </think> treated as truncated thinking "
                    "(a literal marker in a real answer would be misrouted)", conv_id)
                self._add_think_region(split_spans, span, ids, reopen_pos + 1, end, opener)
                continue

            if open_pos is not None:
                self._add_think_region(split_spans, span, ids, self._think_start(ids, open_pos), close_pos, opener)
            self._add_answer_region(split_spans, span, ids, close_pos + 1, end, answer_opener)

        return split_spans
