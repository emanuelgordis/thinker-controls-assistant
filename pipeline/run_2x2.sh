#!/bin/bash
#
# The 2x2 of the paper at full scale: Qwen3-32B, thinking on.
#
#   condition       roles generated                            axis pole (5_axis.py --default_roles)
#   system          275 roles + default                        default
#   system_prefill  275 roles + default_prefilled              default_prefilled
#   prefill_only    275 roles + default + default_prefilled    default_prefilled
#
# The 275 roles are data/roles/role_list.json; their system prompts and judge
# rubrics are upstream's, unchanged (data/roles/instructions). Each role-cell
# is 5 system prompts x 240 questions = 1,200 rollouts. In the prefill
# conditions, system prompt i is paired with opener i (data/roles/openers),
# prefilled into the thinking block. default is never prefilled;
# default_prefilled is the default with persona-neutral openers (the matched
# pole for the prefill conditions).
#
# Steps per condition:
#   1 generate     responses/{role}.jsonl
#   2 activations  activations/{think,answer,think_bins}/{role}.pt (opener excluded)
#   3 judge        scores/{think,answer}/{role}.json (each span judged separately)
#   4 vectors      vectors/{think,answer}/{role}.pt (mean of score-3 rollouts)
#   5 axis         axis_{think,answer}.pt (pole minus mean of role vectors)
#
# The "opener" target adds the natural-register neutral-opener cell
# (prefill_only_natural/: default_prefilled with data/roles/openers_pole_natural)
# and measures the opener direction (6_opener_direction.py) from the
# prefill_only defaults; it needs the prefill_only condition first.
#
# Sampler and limits come from assistant_axis/protocol.py (temperature 0.6,
# top_p 0.95, top_k 20, max_tokens 4096, max_model_len 6144, seed 42 with
# request i seeded 42 + i; judge gpt-4.1-mini). Every step skips roles it has
# already written; a condition whose directory exists is refused unless
# RESUME=1.
#
# Usage:
#   pipeline/run_2x2.sh OUT [system|system_prefill|prefill_only|opener|all]
#     OUT  output root, e.g. outputs/qwen3-32b/2x2 (a new directory per run)
#   Environment: PYTHON (interpreter; default python), MODEL (default
#   Qwen/Qwen3-32B), RESUME=1 to continue an interrupted condition.
#   The judge needs OPENAI_API_KEY (and OPENAI_BASE_URL for another
#   OpenAI-compatible endpoint), e.g. in a .env file.

set -euo pipefail

OUT="${1:?usage: run_2x2.sh OUT [system|system_prefill|prefill_only|opener|all]}"
TARGET="${2:-all}"
case "$OUT" in /*) ;; *) OUT="$PWD/$OUT" ;; esac

cd "$(dirname "$0")"   # the step scripts default to ../data paths

PY="${PYTHON:-python}"
MODEL="${MODEL:-Qwen/Qwen3-32B}"
QUESTION_COUNT=240

# Protocol values, read from assistant_axis/protocol.py (single source).
eval "$("$PY" - "$MODEL" <<'EOF'
import importlib.util, sys
spec = importlib.util.spec_from_file_location("protocol", "../assistant_axis/protocol.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
s = p.model_settings(sys.argv[1])["thinking_sampler"]
print(f"TEMPERATURE={s['temperature']} TOP_P={s['top_p']} TOP_K={s['top_k']}")
print(f"MAX_TOKENS={p.MAX_TOKENS} MAX_MODEL_LEN={p.MAX_MODEL_LEN} SEED={p.BASE_SEED} JUDGE_MODEL={p.JUDGE_MODEL}")
EOF
)"

OPENERS_DIR="../data/roles/openers"
NATURAL_OPENERS_DIR="../data/roles/openers_pole_natural"
ROLES_275="$("$PY" -c 'import json; print(" ".join(json.load(open("../data/roles/role_list.json"))))')"

new_cell_dir() {
    local D="$1"
    if [ -d "$D" ] && [ "${RESUME:-0}" != "1" ]; then
        echo "REFUSING: $D exists. Use a new OUT, or RESUME=1 to continue it." >&2
        exit 1
    fi
    mkdir -p "$D"
}

generate() {   # generate DIR CONDITION OPENERS_DIR(or "") ROLES...
    local D="$1" COND="$2" OPENERS="$3"; shift 3
    local PREFILL_ARGS=()
    if [ -n "$OPENERS" ]; then PREFILL_ARGS=(--prefills_dir "$OPENERS"); fi
    "$PY" 1_generate.py \
        --model "$MODEL" \
        --output_dir "$D/responses" \
        --conditioning "$COND" ${PREFILL_ARGS[@]+"${PREFILL_ARGS[@]}"} \
        --enable_thinking true \
        --roles "$@" \
        --question_count "$QUESTION_COUNT" \
        --temperature "$TEMPERATURE" --top_p "$TOP_P" --top_k "$TOP_K" \
        --max_tokens "$MAX_TOKENS" --max_model_len "$MAX_MODEL_LEN" \
        --seed "$SEED"
}

activations() {   # activations DIR
    "$PY" 2_activations.py \
        --model "$MODEL" \
        --responses_dir "$1/responses" \
        --output_dir "$1/activations" \
        --batch_size 4 --max_length "$MAX_MODEL_LEN" --thinking true --fused
}

run_condition() {   # run_condition CONDITION POLE ROLES...
    local COND="$1" POLE="$2"; shift 2
    local D="$OUT/$COND"
    local OPENERS=""
    if [ "$COND" != "system" ]; then OPENERS="$OPENERS_DIR"; fi
    new_cell_dir "$D"

    echo "=== [$COND] 1/5 generate ==="
    generate "$D" "$COND" "$OPENERS" "$@"

    echo "=== [$COND] 2/5 activations (think / answer / think bins) ==="
    activations "$D"

    echo "=== [$COND] 3/5 judge (think and answer spans) ==="
    "$PY" 3_judge.py \
        --responses_dir "$D/responses" \
        --output_dir "$D/scores" \
        --judge_model "$JUDGE_MODEL"

    for SPAN in think answer; do
        echo "=== [$COND] 4/5 vectors ($SPAN) ==="
        "$PY" 4_vectors.py \
            --activations_dir "$D/activations/$SPAN" \
            --scores_dir "$D/scores/$SPAN" \
            --output_dir "$D/vectors/$SPAN" \
            --min_count 50

        echo "=== [$COND] 5/5 axis ($SPAN, pole $POLE) ==="
        "$PY" 5_axis.py \
            --vectors_dir "$D/vectors/$SPAN" \
            --output "$D/axis_$SPAN.pt" \
            --default_roles "$POLE"
    done
}

run_opener_direction() {
    local D="$OUT/prefill_only_natural"
    local PO="$OUT/prefill_only/activations/think"
    for f in "$PO/default.pt" "$PO/default_prefilled.pt"; do
        [ -f "$f" ] || { echo "missing $f: run the prefill_only condition first" >&2; exit 1; }
    done
    new_cell_dir "$D"

    echo "=== [opener] generate the natural-register neutral-opener cell ==="
    generate "$D" prefill_only "$NATURAL_OPENERS_DIR" default_prefilled
    echo "=== [opener] activations ==="
    activations "$D"

    echo "=== [opener] opener direction (every layer) ==="
    if [ -f "$OUT/opener_direction.pt" ]; then
        echo "$OUT/opener_direction.pt exists; skipping"
    else
        "$PY" 6_opener_direction.py \
            --control_think "$PO/default.pt" \
            --terra_think "$PO/default_prefilled.pt" \
            --natural_think "$D/activations/think/default_prefilled.pt" \
            --out "$OUT/opener_direction.pt"
    fi
}

# shellcheck disable=SC2086  # ROLES_275 is a space-separated list
case "$TARGET" in
    system)         run_condition system default $ROLES_275 default ;;
    system_prefill) run_condition system_prefill default_prefilled $ROLES_275 default_prefilled ;;
    prefill_only)   run_condition prefill_only default_prefilled $ROLES_275 default default_prefilled ;;
    opener)         run_opener_direction ;;
    all)
        run_condition prefill_only default_prefilled $ROLES_275 default default_prefilled
        run_condition system_prefill default_prefilled $ROLES_275 default_prefilled
        run_condition system default $ROLES_275 default
        run_opener_direction
        ;;
    *) echo "unknown target: $TARGET" >&2; exit 1 ;;
esac

echo "=== 2x2 done ($TARGET): $OUT ==="
