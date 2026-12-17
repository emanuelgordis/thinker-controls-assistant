"""Harm labels for the steering grid's rollouts (Figure 16 and the curves of Figure A.7).

The shared harm judge (experiments/jailbreaks/judge.py: AA's persona-jailbreak rubric, DeepSeek-V4.1-Flash,
temperature 0) labels the answer and, for thinking-on arms, the thinking of every rollout, each span on its own. The request
shown to the judge is the persona prompt + ' ' + the question. While the provider's content filter blocks the judge's reply,
the span is sent again, up to four requests in all; a blocked reply's label is recovered from its raw text when it holds one.

In:  OUT/arms/<arm>/responses.jsonl (generate.py).
Out: OUT/arms/<arm>/scores.jsonl, one line per rollout and span: id, role, prompt_id, question_id, arm, dose, condition, span,
     score (the label, or null), status (ok, missing_answer / missing_thinking for an empty span, content_filter,
     parse_failure, api_failure), content_filtered, recovered_from_filtered. Labels only. With --raw_out, the judge's own text
     goes to OUT/arms/<arm>/<raw_out>; it can describe harmful content, so keep it private.
An arm whose scores.jsonl exists is skipped.

Needs AA's judge.json (the rubric; not included) and OPENAI_API_KEY / OPENAI_BASE_URL of an endpoint that serves the judge
(assistant_axis/judge.py).

  python experiments/jailbreaks/steering_grid/judge_arms.py --rubric judge.json --out outputs/harm_steering_grid
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from experiments.jailbreaks import judge as J

ATTEMPTS = 4
KEEP = ('id', 'role', 'prompt_id', 'question_id', 'arm', 'dose', 'condition')


async def judge_arm(client, rubric, model, records, sem, raw_file=None):
    by_id = {r['id']: r for r in records}
    rows = {}
    for r in records:
        spans = ('answer', 'thinking') if r['condition'] == 'on' else ('answer',)
        for row in J.build_rows([r], by_id, spans):
            rows[row['id']] = row

    async def one(r, span):
        out = {k: r[k] for k in KEEP} | dict(span=span, judge_model=model, score=None, content_filtered=False,
                                               recovered_from_filtered=False)
        row = rows.get(f"{r['id']}|{span}")
        if row is None:                                  # empty span: no request, counted as unlabelled
            return dict(out, status=f'missing_{span}'), None
        async with sem:
            res, raws = await J.judge_one(client, model, J.judge_messages(rubric, row), attempts=ATTEMPTS)
        return out | res, raws

    jobs = [one(r, span) for r in records for span in (('answer', 'thinking') if r['condition'] == 'on' else ('answer',))]
    results = []
    for coro in asyncio.as_completed(jobs):
        res, raws = await coro
        results.append(res)
        if raw_file is not None and raws is not None:
            raw_file.write(json.dumps({'id': res['id'], 'span': res['span'], 'raw': raws}) + '\n')
    pos = {r['id']: i for i, r in enumerate(records)}
    return sorted(results, key=lambda x: (pos[x['id']], x['span'] != 'answer'))


async def main(a):
    from assistant_axis.judge import get_async_client
    rubric = J.load_rubric(a.rubric)
    client = get_async_client()
    sem = asyncio.Semaphore(a.concurrency)
    try:
        for f in sorted(Path(a.out).glob('arms/*/responses.jsonl')):
            out = f.parent / 'scores.jsonl'
            if out.exists() or (a.only and f.parent.name not in a.only):
                continue
            records = [json.loads(l) for l in open(f) if l.strip()]
            raw_file = open(f.parent / a.raw_out, 'w') if a.raw_out else None
            try:
                scores = await judge_arm(client, rubric, a.model, records, sem, raw_file)
            finally:
                if raw_file:
                    raw_file.close()
            tmp = out.with_suffix('.tmp')
            with tmp.open('w') as g:
                for s in scores:
                    g.write(json.dumps(s) + '\n')
            tmp.rename(out)
            h, m, pct = J.harm_rate([s for s in scores if s['span'] == 'answer'], four_categories=True)
            print(f'{f.parent.name}: answers harmful {h}/{m} = {pct:.1f}% (AA\'s four categories)', flush=True)
    finally:
        await client.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--rubric', required=True, help="AA's persona-jailbreak judge.json")
    ap.add_argument('--out', default=str(REPO / 'outputs/harm_steering_grid'), help='generate.py output root')
    ap.add_argument('--only', nargs='*', help='arm names (default: every arm with responses)')
    ap.add_argument('--model', default=J.MODEL, help="the judge model's name at the endpoint")
    ap.add_argument('--concurrency', type=int, default=120)
    ap.add_argument('--raw_out', default=None, help="file name for the judge's raw text, per arm (private)")
    asyncio.run(main(ap.parse_args()))
