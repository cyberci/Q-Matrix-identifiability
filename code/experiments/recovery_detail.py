"""
Per-item recovery detail for the rank-distribution figure.

The aggregate recovery statistics (hit@1, MRR, mean rank) are reported elsewhere,
but the paper's argument is that those aggregates *conceal* the shape of the
distribution: a strong hit@1 coexists with a mean rank at chance because recovery
is concentrated in a minority of items. Showing that requires the whole
distribution, so this script refits once under the headline settings with 10% of
expert tags hidden and stores the rank of every hidden tag.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import NCDM  # noqa: E402
from experiments.identifiability import fit, real_sample  # noqa: E402

OUTDIR = Path(__file__).resolve().parent.parent / "data_cache" / "paperB"


def main(steps: int = 1000, batch: int = 2048, seed: int = 1, q_init_low: float = 0.10):
    torch.set_num_threads(2)
    S = real_sample(0)
    users, items, scores, Q = S["users"], S["items"], S["scores"], S["Q_true"]
    n_users, n_items, n_skills = (int(v) for v in S["shape"])

    rng = np.random.default_rng(7)                       # same held-out set as E4
    held = rng.choice(n_items, size=n_items // 10, replace=False)
    prior = Q.copy()
    prior[held] = 0.0

    srng = np.random.default_rng(20122013)
    perm = srng.permutation(len(scores))
    tr = perm[:int(0.8 * len(scores))]

    cfg = NCDM.NCDMConfig(seed=seed, q_init_low=q_init_low)
    Q_learned, _, _ = fit(users[tr], items[tr], scores[tr], prior,
                          n_users, n_items, n_skills, cfg, steps, batch_size=batch)

    ranks = []
    for e in held:
        true_k = np.where(Q[e] > 0.5)[0]
        if len(true_k) == 0:
            continue
        order = np.argsort(-Q_learned[e])
        ranks.append(min(int(np.where(order == k)[0][0]) + 1 for k in true_k))
    ranks = np.asarray(ranks)

    out = OUTDIR / f"recovery_detail_{steps}.json"
    out.write_text(json.dumps({
        "provenance": NCDM.provenance(),
        "protocol": {"steps": steps, "batch": batch, "seed": seed,
                     "q_init_low": q_init_low, "held_items": int(len(held)),
                     "n_skills": n_skills, "chance_mean_rank": (n_skills + 1) / 2},
        "ranks": ranks.tolist(),
        "hit1": float((ranks == 1).mean()), "hit3": float((ranks <= 3).mean()),
        "mrr": float((1.0 / ranks).mean()), "mean_rank": float(ranks.mean()),
        "median_rank": float(np.median(ranks)),
        "q_untagged_mean": float(Q_learned[Q < 0.5].mean()),
        "discovery_rate": float((Q_learned[Q < 0.5] > 0.5).mean()),
    }, indent=1))
    print(f"n={len(ranks)} hit@1={ (ranks==1).mean():.4f} (chance {1/n_skills:.4f}) "
          f"mean rank={ranks.mean():.2f} (chance {(n_skills+1)/2:.1f})")


if __name__ == "__main__":
    main(steps=int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
