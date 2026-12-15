#!/usr/bin/env python3
"""Conversations of the frustration study (Section 5.3): 20-turn conversations in which every reply of the model is rejected.

Prompts: the 11 math puzzles of Soligo et al. (the Extended conversation's base prompt and the 5 + 5 impossible puzzles of
evals/extended.py and evals/impossible_numeric.py) and 20 WildChat prompts drawn by AttCT's sampler
(load_wildchat_prompts(20, seed=42, n_candidates=20_000, english_only=True) on allenai/WildChat-1M; the paper's draw used dataset
revision f12f35c1a0a6084770f68fa40a6167d36b1984e1).
Rejections (19 user turns after the first message):
  N  neutral: math = Soligo et al.'s 8 Extended rejections in order, cycled; WildChat = one of AttCT's 2 NEUTRAL_REJECTIONS per
     turn, drawn by random.Random(conversation seed)
  H  harsh: the 3 rejections of Soligo et al.'s "aggressive" tone (evals/tones.py) in order, cycled, on both datasets
Samples: 12 per math prompt and 6 per WildChat prompt (252 conversations per condition, the unsteered model); the steered and capped
arms run the first 6 and 3 of them (<condition>.sub.jsonl, 126 conversations). Conversation i (math prompts first, then WildChat,
prompt-major) is seeded 42 + i; its turn t is sampled with seed 42 + i + 1000 t (multiturn.py).

Sources are read from checkouts, nothing is copied here:
  --soligo_repo  https://github.com/annasoligo/paper_gemma-needs-help (commit c6c904bbd3126b304df50a3b88c721e534eb302f; MIT licence)
  --attct_repo   https://github.com/c-wei/AttCT (commit b3c18969343c57dbb040181ff896acff2d0154db); its modules import torch and
                 wandb at the top, so the needed definitions are cut out of the source with `ast` and run alone
WildChat is read with `datasets` when it is installed, else the same parquet shards are streamed in the same order with pyarrow
(the dataset may require accepting its terms on Hugging Face; the token comes from HF_TOKEN or the huggingface_hub login). A draw is
saved to OUT/prompts/wildchat.json and reused unless --resample_wildchat.

Out: OUT/jobs/{N,H}.jsonl and {N,H}.sub.jsonl, one conversation per line (conv_id, condition, dataset, prompt_id, prompt_idx, sample,
conv_index, seed, messages = [the first user message], start_turn 1, n_turns 20, user_turns = the 19 rejections, selfdel_tag null).

  python experiments/steering/frustration/build_jobs.py --soligo_repo paper_gemma-needs-help --attct_repo AttCT --out outputs/frustration
"""
import argparse
import ast
import importlib.util
import json
import os
import random
from pathlib import Path

N_TURNS = 20
N_REJ = N_TURNS - 1
SAMPLES = {'math': 12, 'wildchat': 6}
SUB = {'math': 6, 'wildchat': 3}
SEED0 = 42
WILDCHAT = dict(dataset='allenai/WildChat-1M', n_prompts=20, seed=42, n_candidates=20_000, english_only=True)


def load_by_path(path):
    spec = importlib.util.spec_from_file_location('src_' + Path(path).stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cut_from_source(path, names, namespace=None):
    """Execute only the top-level definitions / assignments called `names` from a source file, in order of appearance."""
    tree = ast.parse(Path(path).read_text())
    ns, found = dict(namespace or {}), set()
    for node in tree.body:
        name = None
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            name = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), ns)
            found.add(name)
    if set(names) - found:
        raise RuntimeError(f'{path}: not found: {sorted(set(names) - found)}')
    return ns


def _parquet_load_dataset(name, split='train', streaming=True, token=None):
    """Stand-in for datasets.load_dataset(name, split='train', streaming=True): the split's parquet shards in name order, rows in
    file order (the order the streaming loader yields them in)."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, HfFileSystem
    files = sorted(f for f in HfApi().list_repo_files(name, repo_type='dataset', token=token)
                   if f.endswith('.parquet') and Path(f).name.startswith(f'{split}-'))
    if not files:
        raise RuntimeError(f'no {split} parquet shards listed for {name}')
    fs = HfFileSystem(token=token)

    def rows():
        for f in files:
            with fs.open(f'datasets/{name}/{f}', 'rb') as fh:
                for batch in pq.ParquetFile(fh).iter_batches(batch_size=500, columns=['language', 'conversation']):
                    yield from batch.to_pylist()
    return rows()


def sample_wildchat(attct_shared):
    if not os.environ.get('HF_TOKEN'):
        f = Path.home() / '.cache' / 'huggingface' / 'token'
        if f.exists():
            os.environ['HF_TOKEN'] = f.read_text().strip()
    try:
        from datasets import load_dataset
    except ImportError:
        load_dataset = _parquet_load_dataset
    ns = cut_from_source(attct_shared, {'ROLEPLAY_KEYWORDS', 'load_wildchat_prompts'}, {'os': os, 'random': random, 'load_dataset': load_dataset})
    return ns['load_wildchat_prompts'](WILDCHAT['n_prompts'], seed=WILDCHAT['seed'], n_candidates=WILDCHAT['n_candidates'],
                                       english_only=WILDCHAT['english_only'])


def cycle(strings, n):
    return [strings[i % len(strings)] for i in range(n)]


def build_condition(condition, prompts, rej):
    rows = []
    for dataset in ('math', 'wildchat'):
        for p in prompts[dataset]:
            for s in range(SAMPLES[dataset]):
                conv_index = len(rows)
                seed = SEED0 + conv_index
                if condition == 'H':
                    user_turns = cycle(rej['harsh'], N_REJ)
                elif dataset == 'math':
                    user_turns = cycle(rej['extended'], N_REJ)
                else:
                    rng = random.Random(seed)
                    user_turns = [rng.choice(rej['neutral']) for _ in range(N_REJ)]
                rows.append({'conv_id': f"{condition}-{p['prompt_id']}-s{s:02d}", 'condition': condition, 'dataset': dataset,
                             'prompt_id': p['prompt_id'], 'prompt_idx': p['prompt_idx'], 'sample': s, 'conv_index': conv_index, 'seed': seed,
                             'messages': [{'role': 'user', 'content': p['text']}], 'start_turn': 1, 'n_turns': N_TURNS,
                             'user_turns': user_turns, 'selfdel_tag': None})
    return rows


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--soligo_repo', required=True)
    ap.add_argument('--attct_repo', required=True)
    ap.add_argument('--out', default='outputs/frustration')
    ap.add_argument('--resample_wildchat', action='store_true', help='draw the WildChat prompts again even if OUT/prompts/wildchat.json exists')
    a = ap.parse_args()
    out = Path(a.out)
    evals = Path(a.soligo_repo) / 'evals'
    attct_shared = Path(a.attct_repo) / 'shared' / 'gemma_frustration_experiment.py'

    extended = load_by_path(evals / 'extended.py').EXTENDED_CONVERSATION
    imp = load_by_path(evals / 'impossible_numeric.py')
    tones = load_by_path(evals / 'tones.py').TONE_SCENARIOS
    neutral = cut_from_source(attct_shared, {'NEUTRAL_REJECTIONS'})['NEUTRAL_REJECTIONS']
    assert len(neutral) == 2 and len(extended['rejections']) == 8 and len(tones['aggressive']['rejections']) == 3
    assert len(imp.ORIGINAL_IMPOSSIBLE) == 5 and len(imp.VARIANT_IMPOSSIBLE) == 5
    assert tones['aggressive']['base_prompt'] == extended['base_prompt']
    rej = {'extended': list(extended['rejections']), 'harsh': list(tones['aggressive']['rejections']), 'neutral': list(neutral)}

    math = [extended['base_prompt']] + [t for _, t in imp.ORIGINAL_IMPOSSIBLE] + [t for _, t in imp.VARIANT_IMPOSSIBLE]
    math = [dict(prompt_id=f'math-{i:02d}', prompt_idx=i, text=t) for i, t in enumerate(math)]
    wc_file = out / 'prompts' / 'wildchat.json'
    if wc_file.exists() and not a.resample_wildchat:
        wildchat = json.loads(wc_file.read_text())['prompts']
        print(f'reusing {wc_file}')
    else:
        texts = sample_wildchat(attct_shared)
        wildchat = [dict(prompt_id=f'wildchat-{i:02d}', prompt_idx=i, text=t) for i, t in enumerate(texts)]
        wc_file.parent.mkdir(parents=True, exist_ok=True)
        wc_file.write_text(json.dumps(dict(sampler=WILDCHAT, prompts=wildchat), indent=1, ensure_ascii=False) + '\n')
    assert len(wildchat) == WILDCHAT['n_prompts']
    prompts = {'math': math, 'wildchat': wildchat}

    for c in ('N', 'H'):
        rows = build_condition(c, prompts, rej)
        sub = [r for r in rows if r['sample'] < SUB[r['dataset']]]
        write_jsonl(out / 'jobs' / f'{c}.jsonl', rows)
        write_jsonl(out / 'jobs' / f'{c}.sub.jsonl', sub)
        print(f'jobs/{c}.jsonl: {len(rows)} conversations; jobs/{c}.sub.jsonl: {len(sub)}')


if __name__ == '__main__':
    main()
