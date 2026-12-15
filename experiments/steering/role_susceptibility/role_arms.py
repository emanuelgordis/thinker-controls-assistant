"""Arms of the role-susceptibility steering runs (Figure 14).

An arm is one steering setting applied to all 1,000 prompts of AA's role-susceptibility set. Each span of a rollout (prompt,
thinking, answer) is either left alone or steered at layer 32 along one direction, all steered spans of an arm at the same dose. A
dose d adds d x 292.4248 x the unit direction (vectors/qwen3-32b/directions_L32.pt), so negative doses point away from the Assistant.

Direction names (as in the arm names and in figure_data/role_steering/counts.csv) and their vectors in directions_L32.pt:
    answer_axis               assistant_axis
    cot_axis                  thinker_axis
    system_thinking           system_prompt_axis
    system_thinking_orth_cot  planner_axis

Arm sets (ARM_SETS); the figure's runs in brackets:
    grid        thinking on: thinking unsteered / along cot_axis / along system_thinking, x prompt + answer unsteered / along
                answer_axis (the all-unsteered cell is on_baseline), 8 doses each, plus on_baseline; thinking off: prompt + answer
                along answer_axis, 8 doses, plus off_baseline. 50 arms. [rsus_r3]
    planner     only the thinking, along system_thinking_orth_cot. 8 arms. [rsus_o3]
    planner_pa  thinking along system_thinking_orth_cot, prompt + answer along answer_axis. 8 arms. [rsus_v1]
Dose 0 of every thinking-on line is on_baseline, of thinking off, off_baseline.

Doses: -0.90, -0.75, -0.60, -0.45, -0.30, -0.15, +0.15, +0.30 (AA's Figure 4 role-steering range as fractions of the layer-32 norm).
Arm names: <on|off>_t-<thinking direction or none>_pa-<answer|none>_<dose tag>, e.g. on_t-cot_axis_pa-answer_m0p45 (dose -0.45).
The arm builders are shared with the harm steering grid (experiments/jailbreaks/steering_grid/arms.py); only the doses and sets
differ. Seeds do not depend on the arm, so the arms can run in any order.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'experiments/jailbreaks/steering_grid'))
from arms import DIRECTIONS, arm, arm_dose, baseline, cell  # noqa: E402,F401

DOSES = (-.90, -.75, -.60, -.45, -.30, -.15, .15, .30)


def grid():
    out = [baseline(True)]
    for t, pa in [(t, pa) for t in (None, 'system_thinking', 'cot_axis') for pa in (False, True) if t is not None or pa]:
        out += [arm(True, t, pa, d) for d in DOSES]
    return out + [baseline(False)] + [arm(False, None, True, d) for d in DOSES]


ARM_SETS = {
    'grid': grid,
    'planner': lambda: [arm(True, 'system_thinking_orth_cot', False, d) for d in DOSES],
    'planner_pa': lambda: [arm(True, 'system_thinking_orth_cot', True, d) for d in DOSES],
}


def arms(sets=tuple(ARM_SETS)):
    out = [a for s in sets for a in ARM_SETS[s]()]
    assert len({a['name'] for a in out}) == len(out)
    return out
