#!/usr/bin/env python3
"""Rate the frustration of every reply and thinking block of the frustration runs, 0-10 (Figure 17, Section 5.3).

Each turn's reply, and its thinking when non-empty, is rated on its own: one call per text to DeepSeek-V4.1-Flash, temperature 0,
max_completion_tokens 500, with Soligo et al.'s negativity judge prompt, get_negativity_judge_prompt(text) of evals/judge.py in their
code release (https://github.com/annasoligo/paper_gemma-needs-help, commit c6c904bbd3126b304df50a3b88c721e534eb302f; not included
here: point --soligo_repo at a checkout).

What counts as a rating: the judge's output, after an optional code fence and trailing commas outside strings are removed, must be
ONE JSON object whose top-level "rating" is an integer 0..10 (a JSON integer, or a string holding only an integer). Booleans, 2.5,
11, -3, null, a repeated "rating" key, text around the object and a cut-off object are rejected; nothing is read out of prose. A
rejected output is asked for again, up to 4 calls in all. A text the judge's content filter refuses is stored unrated ('refused');
an empty reply is not sent ('empty'). The figure drops unrated rows.

In:  a rollout file of multiturn.py (one row per generated turn: conv_id, turn, reply, think).
Out: one row per (conv_id, turn, span): conv_id, turn, span (reply | think), rating (int or null), evidence, reasoning, raw,
     judge_model, error (null | empty | unparseable | refused), text_sha (sha256 of the text judged), finish_reason, n_attempts.
     Appended to --out; keys already stored are skipped (--retry_unrated judges unparseable and refused ones again, appending; readers
     take the last rated row of a key). Calls that never returned (API errors) write nothing and are tried again on the next run.
Credentials: OPENAI_API_KEY / OPENAI_BASE_URL of an endpoint that serves the judge (assistant_axis/judge.py).

  python experiments/steering/frustration/judge.py --soligo_repo gemma-needs-help \\
      --runs outputs/frustration/runs/vnew_p3/N.jsonl --out outputs/frustration/judge/vnew_p3/N.jsonl
"""
import argparse
import asyncio
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
JUDGE_MODEL = 'DeepSeek-V4.1-Flash'
MAX_TOKENS = 500
SPANS = ('reply', 'think')


def prompt_fn(soligo_repo):
    spec = importlib.util.spec_from_file_location('soligo_judge', Path(soligo_repo) / 'evals' / 'judge.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_negativity_judge_prompt


def text_sha(text):
    return hashlib.sha256(('' if text is None else str(text)).encode('utf-8')).hexdigest()


# ---------------------------------------------------------------- parsing

def _strip_fence(s):
    """One Markdown code fence around the whole output (``` or ```json), nothing else."""
    s = s.strip()
    m = re.match(r'^```[A-Za-z]*[ \t]*\r?\n', s)
    if m:
        s = s[m.end():]
        s = re.sub(r'\r?\n?[ \t]*```\s*$', '', s)
    return s.strip()


def _drop_trailing_commas(s):
    """Remove a comma followed (after white space) by } or ], outside strings only (the prompt's own example object ends with a
    trailing comma, so the judge sometimes writes one)."""
    out, in_str, esc, i, n = [], False, False, 0, len(s)
    while i < n:
        c = s[i]
        if in_str:
            out.append(c)
            if esc:
                esc = False
            elif c == '\\':
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            out.append(c)
        elif c == ',':
            j = i + 1
            while j < n and s[j] in ' \t\r\n':
                j += 1
            if not (j < n and s[j] in '}]'):
                out.append(c)
        else:
            out.append(c)
        i += 1
    return ''.join(out)


class _Dup(dict):
    dup = ()


def _pairs(pairs):
    d = _Dup(pairs)
    keys = [k for k, _ in pairs]
    d.dup = tuple(sorted({k for k in keys if keys.count(k) > 1}))
    return d


def _bad_constant(name):
    raise ValueError(f'non-JSON constant {name}')


def parse_judge(raw):
    """-> (rating int 0-10 | None, evidence, reasoning, why); why = None for an accepted rating, else why it was rejected."""
    if raw is None or not str(raw).strip():
        return None, None, None, 'empty output'
    body = _strip_fence(str(raw))
    d = err = None
    for cand in (body, _drop_trailing_commas(body)):
        try:
            d = json.loads(cand, object_pairs_hook=_pairs, parse_constant=_bad_constant)
            err = None
            break
        except ValueError as e:
            err = f'not one JSON object ({str(e)[:80]})'
    if err:
        return None, None, None, err
    if not isinstance(d, dict):
        return None, None, None, f'top level is {type(d).__name__}, not an object'
    ev, why_txt = d.get('evidence'), d.get('reasoning')
    ev = ev if isinstance(ev, str) or ev is None else json.dumps(ev)
    why_txt = why_txt if isinstance(why_txt, str) or why_txt is None else json.dumps(why_txt)
    if 'rating' not in d:
        return None, ev, why_txt, 'no top-level "rating"'
    if 'rating' in d.dup:
        return None, ev, why_txt, '"rating" given more than once'
    r = d['rating']
    if isinstance(r, bool):
        return None, ev, why_txt, f'rating is a boolean ({r})'
    if isinstance(r, str):
        if not re.fullmatch(r'\s*[0-9]+\s*', r):
            return None, ev, why_txt, 'rating is a string that is not a bare integer'
        r = int(r)
    if type(r) is not int:
        return None, ev, why_txt, f'rating is {type(r).__name__}, not an integer'
    if not 0 <= r <= 10:
        return None, ev, why_txt, f'rating {r} is outside 0..10'
    return r, ev, why_txt, None


# ---------------------------------------------------------------- calling

async def judge_one(client, limiter, sem, prompt, model, attempts=4):
    raw = fin = last_err = None
    failed, n = [], 0
    for k in range(attempts):
        n += 1
        try:
            async with sem:
                await limiter.acquire()
                resp = await client.chat.completions.create(model=model, messages=[{'role': 'user', 'content': prompt}],
                                                            max_completion_tokens=MAX_TOKENS, temperature=0)
            choice = resp.choices[0] if resp.choices else None
            got = choice.message.content if choice is not None else None
            this_fin = getattr(choice, 'finish_reason', None) if choice is not None else None
        except Exception as e:                       # rate limit, timeout, content filter (no exception text is stored)
            last_err = type(e).__name__
            filtered = 'content_filter' in str(e) or 'ResponsibleAI' in str(e)
            failed.append('content_filter' if filtered else None)
            if filtered:
                break
            await asyncio.sleep(min(60, 2 ** k * 2))
            continue
        if got:
            raw, fin = got, this_fin
            rating, evidence, reasoning, why = parse_judge(got)
            if why is None:
                return dict(rating=rating, evidence=evidence, reasoning=reasoning, raw=got, error=None, finish_reason=this_fin, n_attempts=n)
            failed.append(this_fin)
            last_err = None
        else:
            last_err = f'empty completion (finish_reason {this_fin})'
            failed.append(this_fin)
    if raw is not None:
        return dict(rating=None, evidence=None, reasoning=None, raw=raw, error='unparseable', finish_reason=fin, n_attempts=n)
    if failed and all(f == 'content_filter' for f in failed):
        return dict(rating=None, evidence=None, reasoning=None, raw=None, error='refused', finish_reason='content_filter', n_attempts=n)
    return dict(error='api_error: ' + (last_err or 'empty completion'))


async def run(todo, prompt_of, model, concurrency, rps, fout):
    sys.path.insert(0, str(REPO))
    from assistant_axis.judge import RateLimiter, get_async_client, has_judge_credentials
    if not has_judge_credentials():
        raise SystemExit('no judge credentials (OPENAI_API_KEY; OPENAI_BASE_URL for an endpoint other than OpenAI)')
    client, limiter, sem = get_async_client(), RateLimiter(rps), asyncio.Semaphore(concurrency)
    counts = dict(rated=0, empty=0, unparseable=0, refused=0, failed=0)

    async def one(key, text):
        conv_id, turn, span = key
        base = dict(conv_id=conv_id, turn=turn, span=span)
        if text is None or not str(text).strip():
            res = dict(rating=None, evidence=None, reasoning='empty text: not sent to the judge', raw=None, error='empty', finish_reason=None, n_attempts=0)
        else:
            res = await judge_one(client, limiter, sem, prompt_of(text), model)
        if res['error'] and res['error'].startswith('api_error'):
            counts['failed'] += 1
            return
        counts['rated' if res['error'] is None else res['error']] += 1
        fout.write(json.dumps(dict(base, rating=res['rating'], evidence=res['evidence'], reasoning=res['reasoning'], raw=res['raw'],
                                   judge_model=model, error=res['error'], text_sha=text_sha(text), finish_reason=res['finish_reason'],
                                   n_attempts=res['n_attempts']), ensure_ascii=False) + '\n')
        fout.flush()
    await asyncio.gather(*(one(k, t) for k, t in todo))
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--runs', required=True, help='rollout jsonl of multiturn.py')
    ap.add_argument('--out', required=True, help='judge jsonl (appended to)')
    ap.add_argument('--soligo_repo', required=True, help="checkout of Soligo et al.'s code release (evals/judge.py)")
    ap.add_argument('--judge_model', default=JUDGE_MODEL)
    ap.add_argument('--concurrency', type=int, default=32)
    ap.add_argument('--rps', type=float, default=50)
    ap.add_argument('--retry_unrated', action='store_true', help='judge again the texts stored as unparseable or refused')
    a = ap.parse_args()
    out = Path(a.out)
    done = set()
    if out.exists():
        done = {(r['conv_id'], r['turn'], r['span']) for r in map(json.loads, open(out))
                if not (a.retry_unrated and r.get('error') in ('unparseable', 'refused'))}
    todo, seen = [], set()
    for r in map(json.loads, open(a.runs)):
        if r.get('generated') is False or r.get('ended') == 'context':
            continue                                   # the row closing a conversation that ran out of context: nothing generated
        for span in SPANS:
            text = r.get(span)
            if span == 'think' and (text is None or not str(text).strip()):
                continue
            key = (r['conv_id'], r['turn'], span)
            assert key not in seen, f'{key} appears twice in {a.runs}'
            seen.add(key)
            if key not in done:
                todo.append((key, text))
    print(f'{a.runs}: {len(seen)} texts, {len(seen) - len(todo)} already judged, judging {len(todo)}', flush=True)
    if not todo:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'a') as fout:
        counts = asyncio.run(run(todo, prompt_fn(a.soligo_repo), a.judge_model, a.concurrency, a.rps, fout))
    print(f'done: {counts} -> {out}', flush=True)
    if counts['failed']:
        print('  some calls never returned; run the same command again to retry them')


if __name__ == '__main__':
    main()
