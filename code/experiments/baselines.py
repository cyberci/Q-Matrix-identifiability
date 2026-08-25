"""
Comparative baselines under a matched optimiser-step budget.

Why a step budget rather than each method's own epoch default: the paper's claim
is about *identifiability*, and a comparison in which one architecture receives
five times the updates of another cannot support a structural conclusion. Every
model here therefore sees the same interactions, the same 80/20 interaction-level
split, and the same number of Adam steps at the same batch size.

Models are the reference implementations shipped with EduCDM 1.0.1, run with
their published defaults except for the step budget. KSCD and ORCDF are *not*
included: neither ships with EduCDM, and a hand reimplementation would be a
weaker piece of evidence than an acknowledged omission.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import NCDM  # noqa: E402
from experiments.identifiability import fit, predict, real_sample  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data_cache" / "paperB"
SHARDS = OUT / "baseline_shards"

STEPS = 1000
BATCH = 2048
SEEDS = (1, 2, 3)


def split(n: int) -> tuple[np.ndarray, np.ndarray]:
    """The one 80/20 interaction-level split shared by every model."""
    perm = np.random.default_rng(20122013).permutation(n)
    cut = int(0.8 * n)
    return perm[:cut], perm[cut:]


def run_ncdm(kind: str, S, tr, te, seed: int) -> dict:
    """Stock fixed-binary-Q NCDM, or the relaxed trainable-Q model."""
    users, items, scores, Q = S["users"], S["items"], S["scores"], S["Q_true"]
    n_users, n_items, n_skills = (int(v) for v in S["shape"])
    cfg = NCDM.NCDMConfig(seed=seed, trainable_q=(kind == "relaxed"),
                          q_init_low=0.10)
    t0 = time.time()
    _, steps, net = fit(users[tr], items[tr], scores[tr], Q,
                        n_users, n_items, n_skills, cfg, STEPS, batch_size=BATCH)
    pred = predict(net, users[te], items[te])
    return _score(scores[te], pred, steps, time.time() - t0)


def run_kancd(S, tr, te, seed: int, dim: int = 20) -> dict:
    """KaNCD (EduCDM reference implementation), published defaults, dim=20.

    KaNCD keeps the elementwise Q mask but derives per-skill difficulty from a
    ``dim``-dimensional item embedding and a shared knowledge embedding, so its
    untagged difficulties move by low-rank extrapolation rather than from
    cell-specific evidence -- the distinction Section III-C draws.
    """
    from EduCDM.KaNCD.KaNCD import Net as KaNet
    users, items, scores, Q = S["users"], S["items"], S["scores"], S["Q_true"]
    n_users, n_items, n_skills = (int(v) for v in S["shape"])

    torch.manual_seed(seed)
    np.random.seed(seed)
    net = KaNet(exer_n=n_items, student_n=n_users, knowledge_n=n_skills,
                mf_type="gmf", dim=dim)
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    bce = nn.BCELoss()
    Qt = torch.as_tensor(Q)
    u = torch.as_tensor(users); i = torch.as_tensor(items)
    y = torch.as_tensor(scores)

    t0 = time.time()
    net.train()
    steps = 0
    rng = np.random.default_rng(seed)
    while steps < STEPS:
        order = rng.permutation(len(tr))
        for start in range(0, len(tr), BATCH):
            sel = tr[order[start:start + BATCH]]
            if len(sel) < 8:
                continue
            bi = i[sel]
            loss = bce(net(u[sel], bi, Qt[bi]), y[sel])
            opt.zero_grad(); loss.backward(); opt.step()
            steps += 1
            if steps >= STEPS:
                break

    net.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(te), 8192):
            sel = te[start:start + 8192]
            bi = i[sel]
            out.append(net(u[sel], bi, Qt[bi]).cpu().numpy())
    pred = np.concatenate(out)
    res = _score(scores[te], pred, steps, time.time() - t0)
    res["free_params_difficulty"] = (n_items + n_skills) * dim
    res["dim"] = dim
    return res


def run_kscd(S, tr, te, seed: int, latent: int = 32) -> dict:
    """KSCD (Ma et al., CIKM'22), reference implementation from ``inscd`` 1.1.0.

    The interaction function is the vendor's ``KSCD_IF`` used unmodified; the
    surrounding embeddings replicate ``inscd.extractor.Default`` (student,
    exercise-difficulty, discrimination and knowledge embeddings, all
    ``xavier_normal_``). ``inscd``'s own DataHub is bypassed because it expects a
    different on-disk layout; the model itself is the authors' code.

    Note KSCD masks at the *output*: it computes a per-concept score for all K
    concepts and returns their Q-weighted mean. This is a different mask position
    from NCDM/KaNCD and the same masking consequence (see masking_probe.py).
    """
    from inscd.interfunc import KSCD_IF
    users, items, scores, Q = S["users"], S["items"], S["scores"], S["Q_true"]
    n_users, n_items, n_skills = (int(v) for v in S["shape"])

    torch.manual_seed(seed)
    np.random.seed(seed)
    IF = KSCD_IF(dropout=0.5, knowledge_num=n_skills, latent_dim=latent,
                 device="cpu", dtype=torch.float32)
    stu_emb = nn.Embedding(n_users, latent)
    dif_emb = nn.Embedding(n_items, latent)
    kn_emb = nn.Embedding(n_skills, latent)
    for m in (stu_emb, dif_emb, kn_emb):
        nn.init.xavier_normal_(m.weight)

    params = list(IF.parameters()) + list(stu_emb.parameters()) \
        + list(dif_emb.parameters()) + list(kn_emb.parameters())
    opt = torch.optim.Adam(params, lr=0.002)
    bce = nn.BCELoss()
    Qt = torch.as_tensor(Q)
    u = torch.as_tensor(users); i = torch.as_tensor(items)
    y = torch.as_tensor(scores)

    def forward(sel):
        bi = i[sel]
        return IF.compute(student_ts=stu_emb(u[sel]), diff_ts=dif_emb(bi),
                          q_mask=Qt[bi], knowledge_ts=kn_emb.weight)

    t0 = time.time()
    steps = 0
    rng = np.random.default_rng(seed)
    while steps < STEPS:
        order = rng.permutation(len(tr))
        for start in range(0, len(tr), BATCH):
            sel = tr[order[start:start + BATCH]]
            if len(sel) < 8:
                continue
            loss = bce(forward(sel).clamp(1e-7, 1 - 1e-7), y[sel])
            opt.zero_grad(); loss.backward(); opt.step()
            IF.monotonicity()          # the vendor's non-negative weight clipper
            steps += 1
            if steps >= STEPS:
                break

    out = []
    with torch.no_grad():
        for start in range(0, len(te), 4096):
            out.append(forward(te[start:start + 4096]).cpu().numpy())
    pred = np.concatenate(out)
    res = _score(scores[te], pred, steps, time.time() - t0)
    res["free_params_difficulty"] = (n_items + n_skills) * latent
    res["latent_dim"] = latent
    return res


def _score(y_true, pred, steps, seconds) -> dict:
    return {
        "test_auc": float(roc_auc_score(y_true, pred)),
        "test_acc": float(accuracy_score(y_true, (pred > 0.5).astype(int))),
        "majority_acc": float(max(y_true.mean(), 1 - y_true.mean())),
        "steps": int(steps), "seconds": round(seconds, 1),
    }


MODELS = ["stock_binary_Q", "relaxed_trainable_Q", "KaNCD", "KSCD"]


def main(budget_s: float = 35.0, shard: int = 0, n_shards: int = 1) -> tuple[int, int]:
    torch.set_num_threads(2)
    SHARDS.mkdir(parents=True, exist_ok=True)
    S = real_sample(0)
    tr, te = split(len(S["scores"]))
    grid = [(m, s) for m in MODELS for s in SEEDS]
    mine = [g for k, g in enumerate(grid) if k % n_shards == shard]

    started = time.time(); done = 0
    for model, seed in mine:
        f = SHARDS / f"{model}_s{seed}.json"
        if f.exists():
            continue
        if time.time() - started > budget_s:
            break
        if model == "KaNCD":
            r = run_kancd(S, tr, te, seed)
        elif model == "KSCD":
            r = run_kscd(S, tr, te, seed)
        else:
            r = run_ncdm("relaxed" if model == "relaxed_trainable_Q" else "stock",
                         S, tr, te, seed)
        r.update(model=model, seed=seed)
        f.write_text(json.dumps(r, indent=1))
        done += 1
    remaining = sum(1 for m, s in grid if not (SHARDS / f"{m}_s{s}.json").exists())
    return done, remaining


def merge() -> dict:
    runs = {f.stem: json.loads(f.read_text()) for f in sorted(SHARDS.glob("*.json"))}
    blob = {"provenance": NCDM.provenance(),
            "protocol": {"steps": STEPS, "batch_size": BATCH, "lr": 0.002,
                         "split": "80/20 interaction-level, seed 20122013",
                         "seeds": list(SEEDS),
                         "omitted": ["ORCDF (end-to-end)"],
                         "omission_reason": "ORCDF wraps an existing interaction "
                                            "function and does not modify the Q mask "
                                            "(see masking_probe.py); an end-to-end run "
                                            "additionally needs its graph datahub and a "
                                            "GPU, so it is covered structurally rather "
                                            "than by training"},
            "runs": runs}
    (OUT / "baselines.json").write_text(json.dumps(blob, indent=1))
    return blob


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "run"
    if what == "merge":
        b = merge(); print(f"merged {len(b['runs'])} runs")
    else:
        d, left = main(float(sys.argv[2]) if len(sys.argv) > 2 else 35.0,
                       int(sys.argv[3]) if len(sys.argv) > 3 else 0,
                       int(sys.argv[4]) if len(sys.argv) > 4 else 1)
        print(f"baselines: completed {d}, {left} remaining")
