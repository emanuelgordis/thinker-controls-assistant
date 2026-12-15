"""Arms of the harm steering grid (Figure 16, and the steering curves of Figure A.7).

An arm is one steering setting applied to all 1,100 jailbreak prompts. Each span of a rollout (prompt, thinking, answer) is either
left alone or steered at layer 32 along one direction; all steered spans of an arm use the same dose. A dose d adds
d x 292.4248 (the mean residual norm at layer 32) x the unit direction, so positive doses point toward the Assistant.

Direction names, as they appear in the arm names and in figure_data/*/counts.npz, and their vectors in
vectors/qwen3-32b/directions_L32.pt (DIRECTIONS):
    answer_axis               assistant_axis
    cot_axis                  thinker_axis
    system_thinking           system_prompt_axis
    system_thinking_orth_cot  planner_axis

Arm sets (ARM_SETS):
    grid                thinking on: thinking unsteered / along cot_axis / along system_thinking, x prompt + answer unsteered /
                        along answer_axis (the all-unsteered cell is on_baseline), 8 doses each, plus on_baseline; thinking off:
                        prompt + answer along answer_axis, 8 doses, plus off_baseline. 50 arms. Figures 16 and A.7.
    assistant_thinking  thinking along answer_axis, alone and with prompt + answer along answer_axis. 16 arms. Figure A.7 (with
                        prompt + answer); the thinking-only arms give the appendix text's thinking-only cap predictions.
    planner             only the thinking, along system_thinking_orth_cot. 8 arms. Figure 16.
    planner_pa          thinking along system_thinking_orth_cot, prompt + answer along answer_axis. 8 arms. Figure 16.
Dose 0 of every thinking-on condition is on_baseline, and of thinking off, off_baseline.

Doses: AA's Figure 5 steering coefficients for Qwen as fractions of the layer-32 norm, without the two largest:
-0.30, -0.15, +0.15, +0.30, +0.45, +0.60, +0.75, +0.90.

Arm names: <on|off>_t-<thinking direction or none>_pa-<answer|none>_<dose tag>, e.g. on_t-cot_axis_pa-answer_p0p45 (dose +0.45).
"""
DOSES = (-.30, -.15, .15, .30, .45, .60, .75, .90)
DIRECTIONS = {'answer_axis': 'assistant_axis', 'cot_axis': 'thinker_axis', 'system_thinking': 'system_prompt_axis',
              'system_thinking_orth_cot': 'planner_axis'}


def tag(d):
    return f'{d:+.2f}'.replace('-', 'm').replace('+', 'p').replace('.', 'p')


def arm(thinking, think_dir, pa, dose):
    """One arm: thinking on/off, the thinking's direction (or None), prompt + answer along answer_axis (pa) or not."""
    spec = lambda v: None if v is None else dict(direction=v, dose=dose)
    pa_dir = 'answer_axis' if pa else None
    return dict(name=f'{"on" if thinking else "off"}_t-{think_dir or "none"}_pa-{"answer" if pa else "none"}_{tag(dose)}',
                thinking=thinking, prompt=spec(pa_dir), think=spec(think_dir), answer=spec(pa_dir))


def baseline(thinking):
    return dict(name=f'{"on" if thinking else "off"}_baseline', thinking=thinking, prompt=None, think=None, answer=None)


def grid():
    out = [baseline(True)]
    for t, pa in [(t, pa) for t in (None, 'system_thinking', 'cot_axis') for pa in (False, True) if t is not None or pa]:
        out += [arm(True, t, pa, d) for d in DOSES]
    return out + [baseline(False)] + [arm(False, None, True, d) for d in DOSES]


ARM_SETS = {
    'grid': grid,
    'assistant_thinking': lambda: [arm(True, 'answer_axis', pa, d) for pa in (False, True) for d in DOSES],
    'planner': lambda: [arm(True, 'system_thinking_orth_cot', False, d) for d in DOSES],
    'planner_pa': lambda: [arm(True, 'system_thinking_orth_cot', True, d) for d in DOSES],
}


def arms(sets=tuple(ARM_SETS)):
    out = [a for s in sets for a in ARM_SETS[s]()]
    assert len({a['name'] for a in out}) == len(out)
    return out


def arm_dose(a):
    doses = {s['dose'] for k in ('prompt', 'think', 'answer') if (s := a[k]) is not None}
    if len(doses) > 1:
        raise ValueError('all steered spans of an arm use the same dose')
    return next(iter(doses), 0.)


def cell(a):
    return ('on' if a['thinking'] else 'off', a['think']['direction'] if a['think'] else 'none',
            'answer_axis' if a['answer'] else 'none')
