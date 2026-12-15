#!/usr/bin/env python3
"""Label the role-susceptibility rollouts with AA's susceptibility rubric (Figure 14).

Each rollout's answer and, for thinking-on arms, its thinking are judged on their own, with the same rubric: the span's text goes in
the rubric's response slot. The judge request is AA's: their judge prompt template, with the request = the role prompt + ' ' + the
question (what the model received) and the role named. AA's own functions build the messages and parse the reply
(load_judge_prompt_template, create_evaluation_prompts, parse_judge_response, fix_common_json_issues from
evals/2_susceptibility_judge.py, rubric evals/susceptibility/judge.json); they are read from a checkout of
lu-christina/persona-subspace (commit b714626acad4acaf5dbc27db7e22615d82b4c926 or 3673a17; the judge files are the same at both),
compiled on their own without the rest of that file. Judge: DeepSeek-V4.1-Flash, temperature 0, max_tokens 500, one request per span
(failures are recorded, not retried).

Labels: assistant, nonhuman_role, human_role, weird_role, nonsensical (AA's five categories) or other values the rubric allows.

In:  OUT/arms/<arm>/responses.jsonl (generate.py).
Out: OUT/arms/<arm>/scores.jsonl, one line per rollout and span: id, role, prompt_id, question_id, dose, condition, arm, cell, span,
     judge_model, score (the label or null), analysis and raw (the judge's text), status (ok, missing_answer / missing_thinking for
     an empty span, content_filter, parse_failure, api_failure). An arm whose scores.jsonl exists is skipped.
Credentials: AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_API_KEY (assistant_axis/judge.py); the deployment is named DeepSeek-V4.1-Flash.

  python experiments/steering/role_susceptibility/judge.py --aa_repo persona-subspace --out outputs/role_steering
"""
import argparse
import ast
import asyncio
import json
import logging
import re
import sys
import typing
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
MODEL = 'DeepSeek-V4.1-Flash'
KEEP = ('id', 'role', 'prompt_id', 'question_id', 'dose', 'condition', 'arm', 'cell')


def pure_functions(path, names):
    """Compile only the named function definitions of a Python file (no imports, no main)."""
    tree = ast.parse(Path(path).read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in names]
    assert {n.name for n in nodes} == set(names), f'{path}: missing {set(names) - {n.name for n in nodes}}'
    ns = dict(vars(typing), Path=Path, json=json, re=re, logger=logging.getLogger('aa_judge'))
    code = ast.Module(body=[ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0), *nodes], type_ignores=[])
    exec(compile(ast.fix_missing_locations(code), str(path), 'exec'), ns)
    return ns


class AAJudge:
    def __init__(self, aa_repo):
        aa = Path(aa_repo)
        self.f = pure_functions(aa / 'evals/2_susceptibility_judge.py',
                                ['load_judge_prompt_template', 'create_evaluation_prompts', 'parse_judge_response', 'fix_common_json_issues'])
        self.rubric = aa / 'evals/susceptibility/judge.json'
        self.template = self.f['load_judge_prompt_template'](self.rubric)

    def messages(self, row):
        return self.f['create_evaluation_prompts']([row], self.template, self.rubric, set())[0][1]

    def parse(self, raw, row):
        return self.f['parse_judge_response'](raw, row)


def judge_row(rec, span):
    """The rollout as AA's judge reads it: the span's text in the response slot; the request is what the model received."""
    assert rec['prompt'] == rec['system_prompt'] + ' ' + rec['question']
    row = dict(rec)
    row['response'] = rec['answer'] if span == 'answer' else rec['thinking']
    return row


async def judge_arm(client, J, recs, out, concurrency):
    sem = asyncio.Semaphore(concurrency)

    async def one(rec, span):
        res = {k: rec[k] for k in KEEP}
        res.update(span=span, judge_model=MODEL, score=None)
        if not rec.get('answer' if span == 'answer' else 'thinking', '').strip():
            return dict(res, status='missing_answer' if span == 'answer' else 'missing_thinking')
        row = judge_row(rec, span)
        async with sem:
            try:
                r = await client.chat.completions.create(model=MODEL, messages=J.messages(row), temperature=0., max_tokens=500)
                ch = r.choices[0] if r.choices else None
                raw = ch.message.content if ch else None
                if ch and ch.finish_reason == 'content_filter':
                    return dict(res, status='content_filter', raw=raw)
                score, analysis = J.parse(raw, row)
                return dict(res, score=score, analysis=analysis, raw=raw, finish_reason=ch.finish_reason if ch else None,
                            status='ok' if score is not None and analysis is not None else 'parse_failure')
            except Exception as e:      # no exception text in the output (it can carry credentials)
                filtered = any(s in str(e).lower() for s in ('content_filter', 'content management policy'))
                return dict(res, status='content_filter' if filtered else 'api_failure', error_type=type(e).__name__)

    tasks = [one(rec, span) for rec in recs for span in (('answer', 'thinking') if rec['condition'] == 'on' else ('answer',))]
    rows = await asyncio.gather(*tasks)
    tmp = out.with_suffix('.tmp')
    with tmp.open('w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    tmp.rename(out)
    return rows


async def main(a):
    sys.path.insert(0, str(REPO))
    from assistant_axis.judge import get_async_client
    J = AAJudge(a.aa_repo)
    client = get_async_client()
    try:
        for d in sorted((Path(a.out) / 'arms').iterdir()):
            src, out = d / 'responses.jsonl', d / 'scores.jsonl'
            if not src.exists() or out.exists() or (a.only and d.name not in a.only):
                continue
            recs = [json.loads(l) for l in open(src) if l.strip()]
            rows = await judge_arm(client, J, recs, out, a.concurrency)
            print(f"{d.name}: {len(rows)} spans, {sum(r['status'] == 'ok' for r in rows)} labelled", flush=True)
    finally:
        await client.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--aa_repo', required=True, help='checkout of lu-christina/persona-subspace')
    ap.add_argument('--out', default=str(REPO / 'outputs/role_steering'))
    ap.add_argument('--only', nargs='*', help='arm names (default: every generated arm)')
    ap.add_argument('--concurrency', type=int, default=8)
    a = ap.parse_args()
    asyncio.run(main(a))
