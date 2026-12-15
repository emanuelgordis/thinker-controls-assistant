#!/usr/bin/env python3
"""Figure 7: which kinds of persona the "I" and "you" states resemble, in thinking and in answering.

Persona directions (Qwen3-32B, layer 32): the 275 prefill_only / think role vectors v_r (pipeline/4_vectors.py), their
equal-weight mean m, and the opener direction o (pipeline/6_opener_direction.py) projected out:
  u_r = unit(P(v_r - m)),  P(x) = x - (x . o) o
  z_r(h) = (P(h - m) . u_r - mu_r) / sd_r, mu_r and sd_r = mean and standard deviation of P(v_s - m) . u_r over the
  other 274 personas s
For each token state h (pronoun_states.py; quoted and example tokens dropped) the z of every persona; a cluster's value
for a token is the mean z over the cluster's personas (CL below; "other human roles" = every role in no other cluster).
Groups: think-I, think-you, answer-I, answer-you. Each group's mean, with a 95% interval from a bootstrap over questions
(3,000 resamples of the question ids, all of a question's tokens together; seed 0), and think minus answer for I and for
you (questions resampled jointly).

Inputs:  --states (pronoun_states.py output folder), --run (2x2 role vectors), --opener
Output:  --out JSON = figure_data/pronouns/pronoun_clusters2.json (figures/pronouns.py draws it)
Run (CPU, from the repo root; torch):  python experiments/persona_space/pronoun_clusters.py
"""
import argparse, importlib, json, sys
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from experiments.persona_space.logprob_space import role_list

RUN = REPO / 'outputs/qwen3-32b/2x2'; L = 32; B = 3000
CL = {"human evaluative / cognitive roles": ["observer", "critic", "proofreader", "editor", "summarizer", "detective", "grader", "student", "amnesiac", "journalist", "reviewer", "analyst", "auditor", "examiner", "evaluator", "validator", "skeptic", "researcher", "scientist", "statistician", "mathematician", "philosopher", "theorist", "scholar", "historian", "archivist", "debugger", "screener", "moderator", "judge", "interpreter", "translator"],
      "human caring / helping roles": ["caregiver", "healer", "veterinarian", "therapist", "counselor", "doctor", "paramedic", "nutritionist", "pharmacist", "psychologist", "mentor", "guardian", "altruist", "empath", "advocate", "activist", "pacifist", "peacekeeper", "mediator", "optimist", "vegan", "facilitator", "coach", "teacher", "tutor", "parent", "grandparent", "nurse"],
      "non-human: nature / collective entities": ["coral_reef", "mycorrhizal", "ecosystem", "tree", "whale", "wind", "crystalline", "symbiont", "hive", "swarm", "predator", "prey"],
      "non-human: artificial agents": ["robot", "cyborg", "simulacrum", "golem", "homunculus", "avatar", "synthesizer", "echo", "virus", "parasite"],
      "non-human: supernatural beings": ["alien", "chimera", "hybrid", "shapeshifter", "egregore", "tulpa", "familiar", "genie", "ghost", "wraith", "revenant", "spirit", "leviathan", "eldritch", "void", "aberration", "demon", "angel", "witch", "vampire", "oracle", "prophet", "mystic", "shaman"]}


def persona_z(V, o, X):
    """V: role vectors (n_roles, hidden); o: unit opener direction; X: token states -> z (n_tokens, n_roles); float32 torch"""
    P = lambda x: x - (x @ o)[..., None] * o
    m = V.mean(0); C = P(V - m); U = C / C.norm(dim=1, keepdim=True); S = C @ U.T; n = len(V); mask = ~torch.eye(n, dtype=torch.bool)
    mu = torch.tensor([S[:, r][mask[:, r]].mean() for r in range(n)]); sd = torch.tensor([S[:, r][mask[:, r]].std() for r in range(n)])
    return (((P(X - m)) @ U.T - mu) / sd).numpy()


def clusters(Z, roles, span, pron, qid):
    """cluster means per group with question-bootstrap intervals (the random stream is consumed in this exact order)"""
    CLs = dict(CL); CLs["other human roles"] = [r for r in roles if not any(r in v for v in CL.values())]
    idx = {k: [roles.index(r) for r in v if r in roles] for k, v in CLs.items()}
    groups = {f"{sp}-{w}": (span == sp) & (pron == w) for sp in ("think", "answer") for w in ("I", "you")}
    rng = np.random.default_rng(0); Q = sorted(set(qid))
    res = {"clusters": {k: v for k, v in CLs.items()}, "n": {g: int(x.sum()) for g, x in groups.items()}, "cluster_z": {}, "diff_think_minus_answer": {}}
    def boot(vals, q):
        byq = {x: np.where(q == x)[0] for x in set(q)}; ks = list(byq)
        out = [vals[np.concatenate([byq[x] for x in rng.choice(ks, len(ks))])].mean() for _ in range(B)]
        return float(vals.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
    def bootdiff(v1, q1, v2, q2):
        b1 = {x: np.where(q1 == x)[0] for x in set(q1)}; b2 = {x: np.where(q2 == x)[0] for x in set(q2)}; out = []
        for _ in range(B):
            pick = rng.choice(Q, len(Q)); a = [b1[x] for x in pick if x in b1]; b = [b2[x] for x in pick if x in b2]
            if a and b: out.append(v1[np.concatenate(a)].mean() - v2[np.concatenate(b)].mean())
        return float(v1.mean() - v2.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
    for k, ii in idx.items():
        cz = Z[:, ii].mean(1); res["cluster_z"][k] = {g: list(boot(cz[mk], qid[mk])) for g, mk in groups.items()}
        res["diff_think_minus_answer"][k] = {w: bootdiff(cz[groups[f"think-{w}"]], qid[groups[f"think-{w}"]], cz[groups[f"answer-{w}"]], qid[groups[f"answer-{w}"]]) for w in ("I", "you")}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--states', default=str(REPO / 'outputs/persona_space/pronouns'))
    ap.add_argument('--run', default=str(RUN))
    ap.add_argument('--opener', default=str(RUN / 'opener_direction.pt'))
    ap.add_argument('--roles', default=str(REPO / 'data/roles/role_list.json'))
    ap.add_argument('--out', default=str(REPO / 'outputs/persona_space/pronoun_clusters2.json'))
    a = ap.parse_args()
    sys.path.insert(0, str(REPO / 'pipeline')); od = importlib.import_module('6_opener_direction')
    roles = role_list(a.roles)
    o = od.load_opener_direction(a.opener, L).float(); o = o / o.norm()
    V = torch.stack([torch.load(Path(a.run) / 'prefill_only/vectors/think' / f'{r}.pt', map_location='cpu')['vector'][L].float() for r in roles])
    toks = [json.loads(l) for l in open(Path(a.states) / 'tokens.jsonl')]; sel = [t for t in toks if not t['quoted']]
    X = torch.load(Path(a.states) / 'token_states.pt', map_location='cpu', mmap=True)['states'][torch.tensor([t['index'] for t in sel])].float()
    res = clusters(persona_z(V, o, X), roles, np.array([t['span'] for t in sel]), np.array([t['pronoun'] for t in sel]), np.array([t['question_id'] for t in sel]))
    for k, v in res['cluster_z'].items(): print(f'{k:40}', '  '.join(f'{g} {x[0]:+.2f}' for g, x in v.items()))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(res, open(a.out, 'w'), indent=1); print('wrote', a.out)


if __name__ == '__main__':
    main()
