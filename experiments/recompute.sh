#!/usr/bin/env bash
# Recompute the paper's figure data and Tables 3-5 from the stored outputs on CPU, then compare them with the shipped
# figure_data/. Run from the repo root after `python experiments/download_data.py` (all parts):
#
#   bash experiments/recompute.sh                  # every chain in turn; or name some: space plane mixtures frustration
#   python experiments/compare_figure_data.py      # regenerated vs figure_data/, file by file, and Tables 3-5
#
# The commands are those under "From the stored outputs" in each folder's README. Figure data goes to outputs/<folder>/
# and outputs/figure_data/<key>/; the tracked figure_data/ (the paper's copies) is never written. A chain first removes
# the outputs it makes that its scripts refuse to overwrite. Logs go to outputs/recompute_logs/.
# ordering.py and ordering_nulls.py need Lu et al.'s released Qwen3-32B role vectors. Set AA_VECTORS to their
# qwen-3-32b folder, or the script downloads them (a public dataset) to outputs/aa_released/.
# Set PYTHON to choose the interpreter. Most of the time goes to the six belief maps of the mixtures chain (40-110 minutes
# each on 26 cores, about 5 GB of memory each). They are independent: on a large machine, run those six commands at the
# same time with OMP_NUM_THREADS=4, then belief_map_export.py. The other steps take about an hour in all.
set -u
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
L=outputs/recompute_logs; mkdir -p $L
RUN=outputs/qwen3-32b/2x2
F=outputs/figure_data

aa() {
  if [ -z "${AA_VECTORS:-}" ]; then
    AA_VECTORS=$($PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('lu-christina/assistant-axis-vectors', repo_type='dataset', allow_patterns=['qwen-3-32b/role_vectors/*', 'qwen-3-32b/default_vector.pt'], local_dir='outputs/aa_released'))")/qwen-3-32b
  fi
}

run() {
  local name=$1; shift
  echo "$(date +%T) $name"
  "$@" > $L/$name.log 2>&1 || echo "   FAILED (exit $?): see $L/$name.log"
}

space() {
  local S=experiments/persona_space; aa
  run table_judged3 $PY $S/table_judged3.py
  run table_cka $PY $S/table_cka.py
  run fig1_plane_roles $PY $S/fig1_plane_roles.py
  run logprob_space $PY $S/logprob_space.py
  run fig1_lp_proj $PY $S/fig1_lp_proj.py
  run opener_logprob_direction $PY $S/opener_logprob_direction.py
  run ordering_nulls $PY $S/ordering_nulls.py --released $AA_VECTORS
  run think_vs_answer $PY $S/think_vs_answer.py
  run pronoun_clusters $PY $S/pronoun_clusters.py
}

plane() {
  local P=experiments/persona_plane M=outputs/mixtures; aa
  run rated_sums $PY $P/rated_sums.py
  run persona_words $PY $P/persona_words.py
  run blind_id $PY $P/blind_id.py --run $RUN
  run logprob_axis $PY $P/logprob_axis.py --run $RUN
  run ordering $PY $P/ordering.py --run $RUN --aa $AA_VECTORS
  run rulers $PY $P/rulers.py
  run style_strip $PY $P/style_strip.py
  run pirate_coords $PY $P/pirate_coords.py
  run coordinates $PY $P/coordinates.py --swap_a $M/think_swap/profiles \
    --pairs v5:mix:$M/v5/conflict/profiles --pairs v5:spo:$M/v5/swap_po/profiles --pairs v5:ssp:$M/v5/swap_sp/profiles \
    --pairs lf:mix:$M/lowfloor/conflict/profiles --pairs lf:spo:$M/lowfloor/swap_po/profiles \
    --pairs mix240:mix:$M/mix240/profiles --spn $M/spn/profiles --spn $M/spn_ext/profiles
  run evidence_fit $PY $P/evidence_fit.py
}

mixtures() {
  local M=experiments/mixtures R=$RUN O=outputs/mixtures
  local C=$O/selection/free_cells_cap9.json X=$O/selection/cross_scores.jsonl S=$O/belief_map/states
  rm -rf $F/ab_mixtures $F/ab_systhink $O/additivity
  run judge_ab_mixtures $PY $M/judge_readout.py --cells $C --arm conflict=$O/lowfloor/conflict/scores,$O/v5/conflict/scores \
    --arm swap_po=$O/lowfloor/swap_po/scores,$O/v5/swap_po/scores --run2x2 $R --cross_scores $X --out $F/ab_mixtures
  run judge_ab_systhink $PY $M/judge_readout.py --cells $C --arm swap_po=$O/lowfloor/swap_po/scores,$O/v5/swap_po/scores \
    --arm swap_st=$O/swap_st/scores --run2x2 $R --cross_scores $X --out $F/ab_systhink
  run belief $PY $M/belief.py --profiles $R/profiles --cells $C --arm mixed=$O/lowfloor/conflict,$O/v5/conflict \
    --arm swap=$O/lowfloor/swap_po,$O/v5/swap_po --arm swap_st=$O/swap_st --out $O/belief
  run state $PY $M/state.py --means $O/state_means_L47.pt --cells $C --belief $O/belief/belief.csv --out $O/belief
  run belief_export $PY $M/belief_export.py --belief $O/belief/belief.csv --state $O/belief/state.json --out $F
  run additivity $PY $M/additivity.py --profiles $R/profiles --arm_a $O/think_swap/profiles --arm_b $O/think_swap/profiles \
    --swap_st $O/swap_st/profiles --cells $C --out $O/additivity
  mkdir -p $F/additivity_prior; cp $O/additivity/pairs.csv $F/additivity_prior/
  local BM="$PY $M/belief_map.py --profiles $R/profiles --pole $R/profiles/pole__sysdefault.npz --out $O/belief_map"
  run bm_prompt_side $BM --states $S/prompt_side --span answer --tag _prompt_side
  run bm_prompt_side_think $BM --states $S/prompt_side --span think --tag _prompt_side_vs_think
  run bm_sys_tend $BM --states $S/end_of_think/SYS --pos 0 --tag _sys_tend_vs_answer
  run bm_sys_apre $BM --states $S/end_of_think/SYS --pos 1 --tag _sys_apre_vs_answer
  run bm_arma_armA $BM --states $S/end_of_think/ARMA --pos 1 --param armA --tag _arma_apre_vs_armAanswer_all \
    --profiles $O/think_swap/profiles
  run bm_arma_sys $BM --states $S/end_of_think/ARMA --pos 1 --tag _arma_apre_vs_sysanswer
  run belief_map_export $PY $M/belief_map_export.py --maps $O/belief_map --states $S --out $F
}

frustration() {
  rm -f outputs/frustration/diffs.json $F/ragebait/ragebait.json
  run diffs $PY experiments/steering/frustration/diffs.py --judged outputs/frustration/ratings \
    --out outputs/frustration/diffs.json --figure $F/ragebait/ragebait.json
}

for c in ${@:-space plane mixtures frustration}; do
  case $c in space|plane|mixtures|frustration) echo "== $c"; $c ;; *) echo "unknown chain $c"; exit 1 ;; esac
done
