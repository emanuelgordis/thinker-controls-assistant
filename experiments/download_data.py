#!/usr/bin/env python3
"""Download the paper's stored outputs from Hugging Face and put them where the scripts in experiments/ look by default.

Two datasets hold them:
  emanuelgordis/thinker-controls-assistant-vectors  per-role vectors, axes, pole means, judge scores, layer-32 per-rollout
                                                    activations, the mixture cells' labels and states, pronoun states,
                                                    frustration ratings
  emanuelgordis/thinker-controls-assistant-logits   next-token profiles of the 2x2, its poles and the mixture cells

Parts (--parts, comma-separated; default all). Sizes are downloads; archives are unpacked and then deleted.
  vectors            1 GB   RUN/<cell>/vectors/<span>/<role>.pt (pipeline/4_vectors.py format); RUN/<cell>/axis_<span>.pt,
                            built from them by pipeline/5_axis.py (the run's stored axes, bit for bit); RUN/pole_means.pt;
                            and RUN/opener_direction.pt at every layer, built from the pole means by
                            pipeline/6_opener_direction.py --pole_means
  scores             3 MB   RUN/<cell>/scores/<span>/<role>.json (pipeline/3_judge.py)
  activations       20 GB   RUN/activations_L32/<cell>_<span>.pt: every rollout's span-mean activation at layer 32
                            (experiments/activation_rows.py reads them)
  profiles          18 GB   RUN/profiles/: pipeline/7_profiles.py outputs of the three cells and the poles (34 GB unpacked)
  mixtures           5 GB   outputs/mixtures/: pair selection and judge scores of the mixture cells, the layer-47 means of
                            experiments/mixtures/state.py, the states of experiments/mixtures/belief_map.py
  mixture_profiles  23 GB   outputs/mixtures/<cell set>/profiles/: next-token profiles of the mixture cells and the pasted-
                            thinking cells (45 GB unpacked)
  pronouns          50 MB   outputs/persona_space/pronouns/: experiments/persona_space/pronoun_states.py's outputs
  frustration       10 MB   outputs/frustration/ratings/<arm>/<cond>.jsonl: the frustration judge's ratings (Gemma 4)
RUN = outputs/qwen3-32b/2x2. experiments/README.md says which part each figure needs.

Needs huggingface_hub and torch (uv sync --extra vectors). A finished part is skipped when the script runs again.

  python experiments/download_data.py                          # everything, about 67 GB
  python experiments/download_data.py --parts vectors,scores   # what most activation analyses need
"""
import argparse, csv, gzip, hashlib, json, os, shutil, subprocess, sys, tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
VEC = 'emanuelgordis/thinker-controls-assistant-vectors'
LOG = 'emanuelgordis/thinker-controls-assistant-logits'
CELLS, SPANS = ('system', 'prefill_only', 'system_prefill'), ('think', 'answer')
PROFILE_SHARDS = ('poles', 'system_dense', 'system_rollouts', 'prefill_only_dense', 'prefill_only_rollouts',
                  'system_prefill_dense', 'system_prefill_rollouts')
MIXTURE_SHARDS = ('lowfloor', 'v5', 'swap_st', 'mix240', 'spn', 'think_swap_A', 'think_swap_B')
PARTS = ('vectors', 'scores', 'activations', 'profiles', 'mixtures', 'mixture_profiles', 'pronouns', 'frustration')


class Fetcher:
    def __init__(self, out, token):
        self.tmp = out / f'.download_{os.getpid()}'; self.token = token   # one per process, so two runs can share --out

    def get(self, repo, name):
        from huggingface_hub import hf_hub_download
        return Path(hf_hub_download(repo, name, repo_type='dataset', local_dir=self.tmp, token=self.token))

    def unpack(self, repo, name, dest, rename=None):
        """unpack a .tar.gz from the dataset into dest (member paths kept, or mapped by rename), then delete the download"""
        done = dest / f'.done_{Path(name).name}'
        if done.exists():
            return
        f = self.get(repo, name); dest.mkdir(parents=True, exist_ok=True)
        print(f'unpacking {name} -> {dest}', flush=True)
        with tarfile.open(f, 'r|gz') as t:
            for m in t:
                if rename:
                    m.name = rename(m.name)
                t.extract(m, dest, filter='data') if hasattr(tarfile, 'data_filter') else t.extract(m, dest)
        f.unlink(); done.touch()

    def copy(self, repo, name, to):
        if to.exists():
            return to
        to.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(self.get(repo, name)), to)
        return to


def part_vectors(F, run):
    import torch
    done = run / '.done_vectors'
    if done.exists():
        return
    for cell in CELLS:
        for span in SPANS:
            packed = torch.load(F.get(VEC, f'qwen3-32b/role_vectors/{cell}_{span}.pt'), map_location='cpu', weights_only=True)
            d = run / cell / 'vectors' / span; d.mkdir(parents=True, exist_ok=True)
            for role, v in packed['vectors'].items():
                torch.save({'vector': v.clone(), 'type': packed['types'][role], 'role': role}, d / f'{role}.pt')
            print(f'{cell}/{span}: {len(packed["vectors"])} vectors', flush=True)
    for cell in CELLS:
        for span in SPANS:
            axis = run / cell / f'axis_{span}.pt'
            if not axis.exists():
                subprocess.run([sys.executable, str(REPO / 'pipeline' / '5_axis.py'), '--vectors_dir', str(run / cell / 'vectors' / span),
                                '--output', str(axis), '--default_roles', 'default'], check=True, stdout=subprocess.DEVNULL)
    pm = F.copy(VEC, 'qwen3-32b/pole_means.pt', run / 'pole_means.pt')
    F.copy(VEC, 'qwen3-32b/pole_means.json', run / 'pole_means.json')
    if not (run / 'opener_direction.pt').exists():
        sys.path.insert(0, str(REPO / 'pipeline'))
        import importlib
        importlib.import_module('6_opener_direction').main(['--pole_means', str(pm), '--out', str(run / 'opener_direction.pt')])
    done.touch()


def part_scores(F, run):
    done = run / '.done_scores'
    if done.exists():
        return
    with gzip.open(F.get(VEC, 'qwen3-32b/scores.json.gz'), 'rt') as f:
        S = json.load(f)
    for cell, spans in S.items():
        for span, roles in spans.items():
            d = run / cell / 'scores' / span; d.mkdir(parents=True, exist_ok=True)
            for role, scores in roles.items():
                json.dump(scores, open(d / f'{role}.json', 'w'), indent=2)
    print('scores:', {c: {s: len(r) for s, r in v.items()} for c, v in S.items()}, flush=True)
    done.touch()


def part_activations(F, run):
    for cell in CELLS:
        for span in SPANS:
            F.copy(VEC, f'qwen3-32b/activations_L32/{cell}_{span}.pt', run / 'activations_L32' / f'{cell}_{span}.pt')


def part_profiles(F, run, check):
    for s in PROFILE_SHARDS:
        F.unpack(LOG, f'qwen3-32b/profiles/{s}.tar.gz', run / 'profiles')
    if check:
        verify(F.get(LOG, 'qwen3-32b/profiles/MANIFEST.tsv'), run / 'profiles')


def part_mixtures(F, mix):
    F.unpack(VEC, 'qwen3-32b/mixtures/labels.tar.gz', mix)
    F.copy(VEC, 'qwen3-32b/mixtures/state_means_L47.pt', mix / 'state_means_L47.pt')
    # the archive holds belief_map/<states>; belief_map.py's folders are belief_map/states/<states>
    F.unpack(VEC, 'qwen3-32b/mixtures/belief_map_states.tar.gz', mix,
             rename=lambda n: n.replace('belief_map/', 'belief_map/states/', 1) if n.startswith('belief_map/') else n)


def part_mixture_profiles(F, mix, check):
    for s in MIXTURE_SHARDS:
        F.unpack(LOG, f'qwen3-32b/mixtures/{s}.tar.gz', mix)
    if check:
        verify(F.get(LOG, 'qwen3-32b/mixtures/MANIFEST.tsv'), mix)


def part_pronouns(F, out):
    for f in ('token_states.pt', 'tokens.jsonl'):
        F.copy(VEC, f'qwen3-32b/pronouns/{f}', out / 'persona_space' / 'pronouns' / f)


def part_frustration(F, out):
    from huggingface_hub import list_repo_files
    for name in list_repo_files(VEC, repo_type='dataset', token=F.token):
        if name.startswith('gemma-4-31b/frustration_ratings/'):
            F.copy(VEC, name, out / 'frustration' / 'ratings' / name.split('frustration_ratings/', 1)[1])


def verify(manifest, root):
    """md5 of every unpacked file against the dataset's MANIFEST.tsv (name, bytes, md5, shard, source)"""
    bad = 0
    for r in csv.DictReader(open(manifest), delimiter='\t'):
        p = root / r['name']
        h = hashlib.md5()
        with open(p, 'rb') as f:
            for b in iter(lambda: f.read(1 << 24), b''):
                h.update(b)
        if p.stat().st_size != int(r['bytes']) or h.hexdigest() != r['md5']:
            print('MISMATCH', p); bad += 1
    print(f'{manifest.name}: {"all files match" if not bad else f"{bad} files differ"}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--parts', default=','.join(PARTS), help=f'comma-separated, from {", ".join(PARTS)}')
    ap.add_argument('--out', default=str(REPO / 'outputs'), help='the scripts\' default is <repo>/outputs')
    ap.add_argument('--check', action='store_true', help='md5 every unpacked profile file against the manifests')
    ap.add_argument('--token', default=None, help='Hugging Face token (default: your login or HF_TOKEN)')
    a = ap.parse_args()
    parts = [p for p in a.parts.split(',') if p]
    for p in parts:
        if p not in PARTS:
            ap.error(f'unknown part {p}')
    out = Path(a.out); run = out / 'qwen3-32b' / '2x2'; mix = out / 'mixtures'
    F = Fetcher(out, a.token)
    for p in parts:
        print(f'== {p}', flush=True)
        {'vectors': lambda: part_vectors(F, run), 'scores': lambda: part_scores(F, run),
         'activations': lambda: part_activations(F, run), 'profiles': lambda: part_profiles(F, run, a.check),
         'mixtures': lambda: part_mixtures(F, mix), 'mixture_profiles': lambda: part_mixture_profiles(F, mix, a.check),
         'pronouns': lambda: part_pronouns(F, out), 'frustration': lambda: part_frustration(F, out)}[p]()
    shutil.rmtree(F.tmp, ignore_errors=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
