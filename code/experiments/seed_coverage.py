"""
E3 -- seed coverage for the headline configuration.

The published headline (test AUC 0.7190) was a single run, so it carries no
interval. Seed variability had only been estimated under the reduced 5-epoch
ablation protocol (SD = 0.0013), which is not the same thing. This module
reproduces the headline protocol exactly -- full analytic sample, 60/20/20
interaction-level split, 10 epochs at batch 2048 -- across five seeds.

The split is regenerated per seed, matching the original pipeline, so the reported
spread includes both initialisation and partition variance. That is the quantity a
reader needs in order to judge whether the +0.0096 fixed-vs-trainable difference
and the 0.0022 cross-platform difference are meaningful.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import NCDM  # noqa: E402
from experiments.identifiability import fit, predict, real_sample  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data_cache" / "paperB"
SHARDS = OUT / "e3_shards"

EPOCHS = 10
BATCH = 2048
SEEDS = (20122013, 1, 2, 3, 4)


def headline_split(n: int, seed: int):
    """60/20/20 at interaction level: 20% test, then 25% of the remainder."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = int(0.2 * n)
    test = perm[:n_test]
    rest = perm[n_test:]
    n_val = int(0.25 * len(rest))
    return rest[n_val:], rest[:n_val], test


def fit_resumable(users, items, scores, Q, n_users, n_items, n_skills,
                  cfg, epochs, batch, ckpt: Path, budget_s: float, t_start: float):
    """Train for ``epochs`` epochs across as many invocations as it takes.

    A single headline fit takes roughly 170 s, well beyond this shell's 45 s
    ceiling, and background processes do not survive the call. State is therefore
    checkpointed at every epoch boundary -- the same device ``NCDM.py`` uses so a
    long CPU fit survives interruption. Because each resumption reshuffles the
    batch order, batch sequence differs from an uninterrupted run; that effect is
    bounded by the seed variability this experiment is measuring.
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = NCDM.QRefinedNCDM(n_skills, n_items, n_users, prior_q=Q, config=cfg)
    net = model.ncdm_net

    q_logits = [q for n, q in net.named_parameters() if n == "q_matrix_logits"]
    others = [q for n, q in net.named_parameters() if n != "q_matrix_logits"]
    groups = [{"params": others, "lr": cfg.lr}]
    if q_logits:
        groups.append({"params": q_logits, "lr": cfg.lr_q or cfg.lr})
    opt = torch.optim.Adam(groups)
    bce = torch.nn.BCELoss()

    epoch0, elapsed_before = 0, 0.0
    if ckpt.exists():
        try:
            state = torch.load(ckpt, map_location="cpu")
        except Exception:
            # A checkpoint from before atomic writes may be truncated; restart
            # this seed rather than fail the whole shard.
            ckpt.unlink(missing_ok=True)
            state = None
    else:
        state = None
    if state is not None:
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        epoch0 = state["epoch"]
        elapsed_before = state.get("elapsed", 0.0)

    u = torch.as_tensor(users); i = torch.as_tensor(items)
    y = torch.as_tensor(scores)
    n = len(y)

    for epoch in range(epoch0, epochs):
        if time.time() - t_start > budget_s:
            return None, net, epoch, elapsed_before          # not finished yet
        e0 = time.time()
        net.train()
        rng = np.random.default_rng(cfg.seed * 1000 + epoch)
        order = rng.permutation(n)
        for start in range(0, n, batch):
            sel = order[start:start + batch]
            if len(sel) < 8:
                continue
            bi = i[sel]
            pred = net(u[sel], bi)
            loss = bce(pred, y[sel])
            if net.trainable_q and cfg.lambda_q:
                loss = loss + cfg.lambda_q * net.l1_penalty(bi, cfg)
            opt.zero_grad(); loss.backward(); opt.step()
        elapsed_before += time.time() - e0
        # Atomic write: a checkpoint interrupted mid-save leaves a truncated zip
        # that torch.load cannot read, which destroys the whole run. Write to a
        # temporary file and rename, so the visible checkpoint is always complete.
        tmp = ckpt.with_suffix(".pt.tmp")
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(),
                    "epoch": epoch + 1, "elapsed": elapsed_before}, tmp)
        tmp.replace(ckpt)

    net.eval()
    with torch.no_grad():
        Q_learned = net.q_continuous(None).cpu().numpy()
    return Q_learned, net, epochs, elapsed_before


def main(budget_s: float = 35.0, shard: int = 0, n_shards: int = 1):
    torch.set_num_threads(2)
    SHARDS.mkdir(parents=True, exist_ok=True)
    S = real_sample(0)
    users, items, scores, Q = S["users"], S["items"], S["scores"], S["Q_true"]
    n_users, n_items, n_skills = (int(v) for v in S["shape"])

    t_start = time.time(); done = 0
    mine = [s for k, s in enumerate(SEEDS) if k % n_shards == shard]
    for seed in mine:
        f = SHARDS / f"seed{seed}.json"
        if f.exists():
            continue
        if time.time() - t_start > budget_s:
            break
        tr, va, te = headline_split(len(scores), seed)
        cfg = NCDM.NCDMConfig(seed=seed)          # all headline defaults
        ckpt = SHARDS / f"ckpt_seed{seed}.pt"
        Q_learned, net, reached, elapsed = fit_resumable(
            users[tr], items[tr], scores[tr], Q, n_users, n_items, n_skills,
            cfg, EPOCHS, BATCH, ckpt, budget_s, t_start)
        if Q_learned is None:
            print(f"  seed {seed}: reached epoch {reached}/{EPOCHS}, checkpointed")
            continue

        pred = predict(net, users[te], items[te])
        off = Q_learned[Q < 0.5]; on = Q_learned[Q > 0.5]
        f.write_text(json.dumps({
            "seed": seed, "epochs": EPOCHS, "seconds": round(elapsed, 1),
            "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
            "test_auc": float(roc_auc_score(scores[te], pred)),
            "test_acc": float(accuracy_score(scores[te], (pred > 0.5).astype(int))),
            "test_positive_rate": float(scores[te].mean()),
            "q_mean_tagged": float(on.mean()), "q_mean_untagged": float(off.mean()),
            "discovery_rate": float((off > 0.5).mean()),
        }, indent=1))
        ckpt.unlink(missing_ok=True)
        done += 1
    remaining = sum(1 for s in SEEDS if not (SHARDS / f"seed{s}.json").exists())
    return done, remaining


def merge() -> dict:
    runs = {f.stem: json.loads(f.read_text()) for f in sorted(SHARDS.glob("*.json"))}
    blob = {"provenance": NCDM.provenance(),
            "protocol": {"epochs": EPOCHS, "batch_size": BATCH,
                         "split": "60/20/20 interaction-level, regenerated per seed",
                         "seeds": list(SEEDS), "config": "NCDMConfig() defaults"},
            "runs": runs}
    (OUT / "e3_seed_coverage.json").write_text(json.dumps(blob, indent=1))
    return blob


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "run"
    if what == "merge":
        print("merged", len(merge()["runs"]), "runs")
    else:
        d, left = main(float(sys.argv[2]) if len(sys.argv) > 2 else 35.0,
                       int(sys.argv[3]) if len(sys.argv) > 3 else 0,
                       int(sys.argv[4]) if len(sys.argv) > 4 else 1)
        print(f"E3: completed {d}, {left} remaining")
