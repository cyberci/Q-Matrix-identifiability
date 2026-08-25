"""
Identifiability experiments for the Q-matrix refinement paper (paper B).

Two studies live here.

E1 -- observations-per-cell phase transition
    Synthetic response data are generated from a known ground-truth Q-matrix
    under a compensatory response model with a guessing floor. The ratio

        rho = N / (E * K)

    is swept by varying the number of responses N at fixed item and skill
    counts. For each rho the relaxed-Q model of ``NCDM.py`` is fitted and the
    learned Q is scored against the ground truth. This converts the two
    anecdotal real-data points (rho = 0.29 inert, rho = 5.06 workable) into a
    calibrated curve, which is what makes the criterion a criterion.

E4 -- initialiser sensitivity
    ``q_init_low`` encodes a prior that untagged skills are unlikely. The
    headline run reports 40% of untagged cells "discovered" (q > 0.5) starting
    from 0.10. That number is not interpretable until we know how much of it is
    selective and how much is a global upward drift of the initialiser. This
    study sweeps q_init_low and reports both the discovery rate and a
    *selectivity* measure (cell-level AUC against the held-out expert tags),
    which drift cannot inflate.

Both studies write incrementally to JSON so a long grid survives interruption.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import NCDM  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent.parent / "data_cache" / "paperB"
OUT_DIR.mkdir(parents=True, exist_ok=True)

#: Guessing floor of the generative model. Set to the value *induced* by the
#: trained network on the real data, so the synthetic study is calibrated to the
#: same response regime rather than to an arbitrary constant.
C_GUESS = 0.2049


# ---------------------------------------------------------------------------
# synthetic generator
# ---------------------------------------------------------------------------

def synth(n_items: int, n_skills: int, n_students: int, n_responses: int,
          seed: int, skills_per_item: int = 1) -> dict:
    """Generate responses from a known Q-matrix.

    The response model is compensatory over the skills an item requires, with a
    guessing floor -- the same qualitative family the NCDM prediction net can
    represent, so a failure to recover Q cannot be blamed on model mismatch:

        p = c + (1 - c) * sigmoid( a * mean_k in Q_e ( theta_sk - beta_ek ) )

    ``skills_per_item = 1`` matches the real corpus, whose expert Q is 99.87%
    one-hot at assistment granularity.
    """
    rng = np.random.default_rng(seed)

    # ground-truth Q: every item requires ``skills_per_item`` distinct skills,
    # and every skill is used by at least one item.
    Q = np.zeros((n_items, n_skills), dtype=np.float32)
    for e in range(n_items):
        picks = rng.choice(n_skills, size=skills_per_item, replace=False)
        Q[e, picks] = 1.0
    for k in range(n_skills):                     # guarantee no empty skill
        if Q[:, k].sum() == 0:
            Q[rng.integers(n_items), k] = 1.0

    theta = rng.normal(0.0, 1.0, size=(n_students, n_skills)).astype(np.float32)
    beta = rng.normal(0.0, 0.7, size=(n_items, n_skills)).astype(np.float32)
    a = 1.7                                        # discrimination

    users = rng.integers(0, n_students, size=n_responses)
    items = rng.integers(0, n_items, size=n_responses)

    diff = theta[users] - beta[items]              # (N, K)
    qrow = Q[items]                                # (N, K)
    z = a * (diff * qrow).sum(1) / np.maximum(qrow.sum(1), 1.0)
    p = C_GUESS + (1.0 - C_GUESS) / (1.0 + np.exp(-z))
    scores = (rng.random(n_responses) < p).astype(np.float32)

    return {"users": users.astype(np.int64), "items": items.astype(np.int64),
            "scores": scores, "Q": Q, "p_mean": float(p.mean())}


# ---------------------------------------------------------------------------
# fitting
# ---------------------------------------------------------------------------

def fit(users, items, scores, prior_q, n_students, n_items, n_skills,
        cfg: NCDM.NCDMConfig, max_steps: int, batch_size: int = 512):
    """Fit the relaxed-Q model under a fixed optimiser-step budget.

    A step budget rather than an epoch budget keeps compute comparable across
    the sweep: at fixed epochs a large-N configuration would receive orders of
    magnitude more updates than a small-N one, which would confound sample size
    with optimisation effort -- exactly the confound the study is about.
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    model = NCDM.QRefinedNCDM(n_skills, n_items, n_students,
                              prior_q=prior_q, config=cfg)
    net = model.ncdm_net

    q_logits = [p for n, p in net.named_parameters() if n == "q_matrix_logits"]
    others = [p for n, p in net.named_parameters() if n != "q_matrix_logits"]
    groups = [{"params": others, "lr": cfg.lr}]
    if q_logits:
        groups.append({"params": q_logits, "lr": cfg.lr_q or cfg.lr})
    opt = torch.optim.Adam(groups)
    bce = torch.nn.BCELoss()

    u = torch.as_tensor(users)
    i = torch.as_tensor(items)
    y = torch.as_tensor(scores)
    n = len(y)

    net.train()
    steps = 0
    rng = np.random.default_rng(cfg.seed)
    while steps < max_steps:
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            sel = order[start:start + batch_size]
            if len(sel) < 8:
                continue
            bu, bi, by = u[sel], i[sel], y[sel]
            pred = net(bu, bi)
            loss = bce(pred, by)
            if net.trainable_q and cfg.lambda_q:
                loss = loss + cfg.lambda_q * net.l1_penalty(bi, cfg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            steps += 1
            if steps >= max_steps:
                break

    net.eval()
    with torch.no_grad():
        Q_learned = net.q_continuous(None).cpu().numpy()
    return Q_learned, steps, net


@torch.no_grad()
def predict(net, users, items, batch_size: int = 8192) -> np.ndarray:
    """Held-out predictions in bounded-memory batches."""
    net.eval()
    out = []
    u = torch.as_tensor(users)
    i = torch.as_tensor(items)
    for start in range(0, len(users), batch_size):
        out.append(net(u[start:start + batch_size],
                       i[start:start + batch_size]).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


# ---------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------

def score_recovery(Q_true: np.ndarray, Q_learned: np.ndarray,
                   held_items: np.ndarray, q_init_low: float) -> dict:
    """Score recovery on the items whose tags were hidden before training.

    ``cell_auc`` is the primary metric: it ranks the K candidate cells of every
    held-out item by learned q and measures separation from the ground truth.
    Being a ranking statistic it is invariant to a uniform upward drift of the
    initialiser, which the raw "discovered cell" count is not -- that is exactly
    the distinction E4 exists to make.
    """
    sub_true = Q_true[held_items]
    sub_learn = Q_learned[held_items]
    K = Q_true.shape[1]

    flat_t = sub_true.ravel()
    flat_l = sub_learn.ravel()
    cell_auc = (float(roc_auc_score(flat_t, flat_l))
                if 0 < flat_t.sum() < len(flat_t) else float("nan"))

    # rank of each item's true skill among the K candidates (1 = best)
    ranks, hits1 = [], 0
    for r in range(len(held_items)):
        order = np.argsort(-sub_learn[r])
        true_k = np.where(sub_true[r] > 0.5)[0]
        if len(true_k) == 0:
            continue
        pos = min(int(np.where(order == k)[0][0]) + 1 for k in true_k)
        ranks.append(pos)
        hits1 += int(pos == 1)
    ranks = np.asarray(ranks, dtype=float)

    # normalised rank: 0 = perfect, 0.5 = chance, comparable across K
    norm_rank = float((ranks.mean() - 1.0) / (K - 1.0)) if len(ranks) else float("nan")

    off = Q_learned[Q_true < 0.5]
    on = Q_learned[Q_true > 0.5]
    return {
        "cell_auc": cell_auc,
        "hit1": float(hits1 / max(len(ranks), 1)),
        "hit1_chance": 1.0 / K,
        "mean_rank": float(ranks.mean()) if len(ranks) else float("nan"),
        "chance_rank": (K + 1) / 2.0,
        "norm_rank": norm_rank,
        "n_held": int(len(ranks)),
        "q_mean_on": float(on.mean()), "q_mean_off": float(off.mean()),
        "disp_off": float(np.abs(off - q_init_low).mean()),
        "max_disp_off": float(np.abs(off - q_init_low).max()),
        "crossed_off": int((off > 0.5).sum()), "n_off": int(off.size),
    }


# ---------------------------------------------------------------------------
# E1 driver -- resumable grid
# ---------------------------------------------------------------------------

E1_PATH = OUT_DIR / "e1_rho_sweep.json"

#: Fixed synthetic geometry. Item and student counts are held constant so that
#: rho varies only through the response count N -- otherwise a change in rho
#: would confound sample size with grid size.
E1_ITEMS, E1_STUDENTS = 300, 1500
E1_RHOS = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]

#: Optimiser-step budget, held constant across the grid (see ``fit``).
E1_STEPS = 2000

#: K = 30 mirrors the real analytic sample and carries three seeds for error
#: bars; K = 5 and 10 carry one seed each and exist to show that the criterion
#: is governed by rho rather than by the skill count.
#: All three K arms carry three seeds. A single seed proved far too noisy at
#: K = 5 and K = 10, where the held-out cell count (30 items x K) is small
#: enough that the cell-level AUC has a wide sampling distribution.
E1_GRID = [(K, r, s) for K in (30, 10, 5) for r in E1_RHOS for s in (1, 2, 3)]


def _load(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"runs": {}, "provenance": NCDM.provenance()}


def _save(path: Path, blob: dict) -> None:
    path.write_text(json.dumps(blob, indent=1))


E1_SHARD_DIR = OUT_DIR / "e1_shards"

E1_CONFIG = {
    "items": E1_ITEMS, "students": E1_STUDENTS, "steps": E1_STEPS,
    "rhos": E1_RHOS, "c_guess": C_GUESS, "held_fraction": 0.10,
    "lambda_q": 1e-3, "lr_q": 0.05, "q_init_low": 0.10, "q_init_high": 0.90,
    "batch_size": 512, "skills_per_item": 1,
}


def run_e1(budget_s: float = 35.0, shard: int = 0, n_shards: int = 1) -> tuple[int, int]:
    """Process this shard's slice of the E1 grid within ``budget_s``.

    Each completed run is written to its own file under ``e1_shards/`` so that
    concurrent workers never contend for one document; :func:`merge_e1` folds
    them into the final artefact.
    """
    torch.set_num_threads(2)
    E1_SHARD_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    done = 0
    mine = [g for i, g in enumerate(E1_GRID) if i % n_shards == shard]
    for K, rho, seed in mine:
        key = f"K{K}_rho{rho}_s{seed}"
        shard_file = E1_SHARD_DIR / f"{key}.json"
        if shard_file.exists():
            continue
        if time.time() - started > budget_s:
            break
        N = max(16, int(round(rho * E1_ITEMS * K)))
        d = synth(E1_ITEMS, K, E1_STUDENTS, N, seed=1000 + seed)

        rng = np.random.default_rng(7)             # same held-out set per K
        held = rng.choice(E1_ITEMS, size=max(1, E1_ITEMS // 10), replace=False)
        prior = d["Q"].copy()
        prior[held] = 0.0

        cfg = NCDM.NCDMConfig(seed=seed)
        t0 = time.time()
        Q_learned, steps, _ = fit(d["users"], d["items"], d["scores"], prior,
                                  E1_STUDENTS, E1_ITEMS, K, cfg, E1_STEPS)
        elapsed = time.time() - t0

        # An item with no responses at all is unrecoverable by construction;
        # scoring it would inject pure noise into the low-rho end, so the
        # primary metric is restricted to held-out items that were actually
        # answered. The count is reported so the restriction is auditable.
        seen = np.bincount(d["items"], minlength=E1_ITEMS)
        held_seen = held[seen[held] > 0]
        m_all = score_recovery(d["Q"], Q_learned, held, cfg.q_init_low)
        m_seen = (score_recovery(d["Q"], Q_learned, held_seen, cfg.q_init_low)
                  if len(held_seen) else m_all)

        shard_file.write_text(json.dumps({
            "K": K, "rho": rho, "seed": seed, "N": N,
            "steps": steps, "seconds": round(elapsed, 2),
            "p_mean": d["p_mean"], "score_mean": float(d["scores"].mean()),
            "n_held_seen": int(len(held_seen)),
            "responses_per_held_item": float(seen[held].mean()),
            "all": m_all, "seen": m_seen,
        }, indent=1))
        done += 1
    remaining = sum(1 for K, r, s in E1_GRID
                    if not (E1_SHARD_DIR / f"K{K}_rho{r}_s{s}.json").exists())
    return done, remaining


def merge_e1() -> dict:
    """Fold the per-run shards into a single artefact."""
    runs = {}
    for f in sorted(E1_SHARD_DIR.glob("*.json")):
        runs[f.stem] = json.loads(f.read_text())
    blob = {"provenance": NCDM.provenance(), "config": E1_CONFIG, "runs": runs}
    _save(E1_PATH, blob)
    return blob


# ---------------------------------------------------------------------------
# E4 driver -- initialiser sensitivity on the real corpus
# ---------------------------------------------------------------------------

E4_PATH = OUT_DIR / "e4_qinit.json"
E4_SHARD_DIR = OUT_DIR / "e4_shards"

#: The value adopted in the headline run is 0.10. The sweep brackets it by a
#: factor of five in both directions, and includes 0.50 -- the "no prior"
#: setting, where tagged and untagged cells start indistinguishable.
E4_QINIT_LOW = [0.02, 0.05, 0.10, 0.20, 0.50]

#: Fixed optimiser-step budget, as in E1: without it a larger sample would
#: receive more updates and confound sample size with optimisation effort.
E4_STEPS = 1000
E4_BATCH = 2048

#: (label, max_interactions). The two regimes differ only in rho, so the pair
#: doubles as a within-corpus replication of the E1 criterion.
E4_REGIMES = [("ablation", 400_000), ("headline", 0)]

E4_GRID = [(reg, q, s) for reg, _ in E4_REGIMES for q in E4_QINIT_LOW for s in (1, 2, 3)]


def real_sample(max_interactions: int) -> dict:
    """Build (and disk-cache) the real analytic sample for a given size cap.

    Returns flat numeric arrays only. ``build_interactions`` hands back
    DataFrames plus a ``knowledge_code`` column holding a *list* of skills per
    item, so the expert Q is materialised here (via ``NCDM.build_prior_q``)
    rather than reconstructed by every caller.
    """
    tag = max_interactions or "full"
    cache = OUT_DIR / f"real_sample_{tag}.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}

    from assistments_dashboard import data as D  # local import: heavy
    cfg = NCDM.NCDMConfig(max_interactions=max_interactions)
    built = NCDM.build_interactions(D.load_columns(NCDM.SOURCE_COLUMNS), cfg)

    results = built["results"]
    items = built["items"]
    n_items = int(built["item_ids"].shape[0])
    n_skills = int(built["skill_ids"].shape[0])
    n_users = int(built["user_ids"].shape[0])

    item2knowledge = dict(zip(items["item_id"].to_numpy(),
                              items["knowledge_code"].to_numpy()))
    # build_prior_q expects 1-based codes and returns an (n_items, K) binary
    # matrix; NCDM sizes its tables from max(id), hence the +1 offsets there.
    Q_true = NCDM.build_prior_q(item2knowledge, n_items, n_skills).astype(np.float32)

    out = {
        "users": results["user_id"].to_numpy().astype(np.int64) - 1,
        "items": results["item_id"].to_numpy().astype(np.int64) - 1,
        "scores": results["score"].to_numpy().astype(np.float32),
        "Q_true": Q_true,
        "shape": np.array([n_users, n_items, n_skills], dtype=np.int64),
    }
    np.savez_compressed(cache, **out)
    return out


def run_e4(budget_s: float = 35.0, shard: int = 0, n_shards: int = 1) -> tuple[int, int]:
    """Sweep ``q_init_low`` in both rho regimes; resumable, shardable."""
    torch.set_num_threads(2)
    E4_SHARD_DIR.mkdir(parents=True, exist_ok=True)
    started = time.time()
    done = 0
    mine = [g for i, g in enumerate(E4_GRID) if i % n_shards == shard]
    cache: dict[str, dict] = {}

    for regime, q_low, seed in mine:
        key = f"{regime}_q{q_low}_s{seed}"
        shard_file = E4_SHARD_DIR / f"{key}.json"
        if shard_file.exists():
            continue
        if time.time() - started > budget_s:
            break

        cap = dict(E4_REGIMES)[regime]
        if regime not in cache:
            cache[regime] = real_sample(cap)
        S = cache[regime]

        users, items, scores = S["users"], S["items"], S["scores"]
        Q_true = S["Q_true"]
        n_users, n_items, n_skills = (int(v) for v in S["shape"])

        # Hide 10% of the expert tags before training, exactly as in the
        # published recovery protocol, so that a *selectivity* metric is
        # available alongside the raw discovery count.
        rng = np.random.default_rng(7)
        held = rng.choice(n_items, size=max(1, n_items // 10), replace=False)
        prior = Q_true.copy()
        prior[held] = 0.0

        # interaction-level 80/20 split, fixed across the sweep
        srng = np.random.default_rng(20122013)
        perm = srng.permutation(len(scores))
        cut = int(0.8 * len(scores))
        tr, te = perm[:cut], perm[cut:]

        cfg = replace(NCDM.NCDMConfig(), seed=seed, q_init_low=q_low)
        t0 = time.time()
        Q_learned, steps, net = fit(users[tr], items[tr], scores[tr], prior,
                                    n_users, n_items, n_skills, cfg,
                                    E4_STEPS, batch_size=E4_BATCH)
        elapsed = time.time() - t0

        pred = predict(net, users[te], items[te])
        y_te = scores[te]
        test_auc = (float(roc_auc_score(y_te, pred))
                    if 0 < y_te.sum() < len(y_te) else float("nan"))

        rho = len(scores) / (n_items * n_skills)
        m_seen = score_recovery(Q_true, Q_learned, held, q_low)

        # Discovery counted the way the literature counts it: untagged cells
        # whose learned q exceeds 0.5. Reported next to the selectivity metric
        # so the two can be compared directly.
        off_mask = Q_true < 0.5
        off = Q_learned[off_mask]
        on = Q_learned[Q_true > 0.5]
        shard_file.write_text(json.dumps({
            "regime": regime, "q_init_low": q_low, "seed": seed,
            "n_interactions": int(len(scores)), "n_items": n_items,
            "n_skills": n_skills, "n_users": n_users, "rho": rho,
            "steps": steps, "seconds": round(elapsed, 2),
            "test_auc": test_auc, "test_positive_rate": float(y_te.mean()),
            "discovery_rate": float((off > 0.5).mean()),
            "discovered_cells": int((off > 0.5).sum()),
            "confirmed_rate": float((on > 0.5).mean()),
            "q_mean_tagged": float(on.mean()), "q_mean_untagged": float(off.mean()),
            "disp_untagged": float(np.abs(off - q_low).mean()),
            "recovery": m_seen,
        }, indent=1))
        done += 1

    remaining = sum(1 for r, q, s in E4_GRID
                    if not (E4_SHARD_DIR / f"{r}_q{q}_s{s}.json").exists())
    return done, remaining


def merge_e4() -> dict:
    runs = {f.stem: json.loads(f.read_text())
            for f in sorted(E4_SHARD_DIR.glob("*.json"))}
    blob = {"provenance": NCDM.provenance(),
            "config": {"steps": E4_STEPS, "batch_size": E4_BATCH,
                       "q_init_high": 0.90, "lambda_q": 1e-3, "lr_q": 0.05,
                       "held_fraction": 0.10, "split": "80/20 interaction-level",
                       "q_init_low_grid": E4_QINIT_LOW},
            "runs": runs}
    _save(E4_PATH, blob)
    return blob


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "e1"
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 35.0
    if which == "e1":
        shard = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        n_shards = int(sys.argv[4]) if len(sys.argv) > 4 else 1
        d, left = run_e1(budget, shard, n_shards)
        print(f"E1 shard {shard}/{n_shards}: completed {d} run(s), {left} remaining overall")
    elif which == "e4":
        shard = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        n_shards = int(sys.argv[4]) if len(sys.argv) > 4 else 1
        d, left = run_e4(budget, shard, n_shards)
        print(f"E4 shard {shard}/{n_shards}: completed {d} run(s), {left} remaining overall")
    elif which == "merge-e4":
        b = merge_e4()
        print(f"E4: merged {len(b['runs'])} runs -> {E4_PATH.name}")
    elif which == "merge-e1":
        b = merge_e1()
        print(f"E1: merged {len(b['runs'])} runs -> {E1_PATH.name}")