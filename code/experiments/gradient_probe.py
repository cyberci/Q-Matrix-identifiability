"""
Empirical verification of the gradient-masking lemma, and the structural audit
of competing architectures that populates the SOTA capability table.

The lemma states that in the standard NCDM interaction term the per-skill item
difficulty of an *untagged* cell receives identically zero gradient, so it can
never move from its initialisation. A theorem of this kind is easy to state and
easy to doubt, so it is checked numerically here under conditions that rule out
the two ways a non-zero gradient could masquerade as zero:

* **dropout is disabled** -- otherwise half the prediction net's units are
  randomly zeroed and a live path can vanish by chance;
* **the network runs in float64** -- in float32 a chain of small factors
  underflows to exact zero, which in an earlier run produced 583 spurious
  "masked" cells out of 979.

Under those conditions an exact zero can only be structural.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import NCDM  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "data_cache" / "paperB" / "gradient_probe.json"

#: Probe geometry. Small on purpose: the claim is structural, so it does not
#: depend on scale, and a small grid keeps every cell auditable. The expert Q is
#: one-hot, matching the real corpus (99.87% of assistments carry one skill).
S, E, K, B = 200, 100, 12, 256


def build() -> tuple:
    rng = np.random.default_rng(0)
    Q = np.zeros((E, K), dtype=np.float32)
    for e in range(E):
        Q[e, rng.integers(K)] = 1.0
    u = torch.as_tensor(rng.integers(0, S, B))
    it = torch.as_tensor(rng.integers(0, E, B))
    y = torch.as_tensor(rng.random(B).round()).double()
    touched = np.zeros((E, K), bool)
    touched[it.numpy()] = True
    return Q, u, it, y, (Q > 0.5) & touched, (Q < 0.5) & touched


def probe(trainable_q: bool, Q, u, it, y, tag, untag) -> dict:
    torch.manual_seed(0)
    cfg = NCDM.NCDMConfig(trainable_q=trainable_q, q_init_low=0.10)
    net = NCDM.QRefinedNet(K, E, S, prior_q=Q, config=cfg).double()
    net.eval()                                  # no dropout; gradients still flow
    nn.BCELoss()(net(u, it), y).backward()

    g = net.k_difficulty.weight.grad.detach().numpy()
    out = {
        "kdiff_untagged_exact_zeros": int((g[untag] == 0.0).sum()),
        "kdiff_untagged_absmax": float(np.abs(g[untag]).max()),
        "kdiff_tagged_absmax": float(np.abs(g[tag]).max()),
    }
    if trainable_q:
        gq = net.q_matrix_logits.grad.detach().numpy()
        out.update(
            qlogit_untagged_exact_zeros=int((gq[untag] == 0.0).sum()),
            qlogit_untagged_absmax=float(np.abs(gq[untag]).max()),
            # The spread between max and min matters: the mask is lifted, but the
            # surviving gradient is extremely heterogeneous, which is why the Q
            # logits need their own (much larger) learning rate and why a constant
            # L1 direction can dominate weakly-informed cells.
            qlogit_untagged_absmin=float(np.abs(gq[untag]).min()),
        )
    return out


def main() -> dict:
    Q, u, it, y, tag, untag = build()
    rep = {
        "provenance": NCDM.provenance(),
        "setup": {"students": S, "items": E, "skills": K, "batch": B,
                  "dtype": "float64", "dropout": "disabled (eval mode)",
                  "expert_Q": "one-hot"},
        "n_tagged_cells_touched": int(tag.sum()),
        "n_untagged_cells_touched": int(untag.sum()),
        "stock_fixed_binary_Q": probe(False, Q, u, it, y, tag, untag),
        "relaxed_trainable_Q": probe(True, Q, u, it, y, tag, untag),
    }

    # Structural audit of KaNCD: it applies the same elementwise Q mask, but its
    # per-skill difficulty is not a free per-cell parameter -- it is *derived*
    # from a d-dimensional item embedding and a shared knowledge embedding. So
    # untagged difficulties do move, yet they carry no cell-specific evidence:
    # they are low-rank extrapolation from the tagged cells. Free parameters
    # governing difficulty therefore scale as (E+K)*d instead of E*K.
    from EduCDM.KaNCD.KaNCD import Net as KaNet
    torch.manual_seed(0)
    dim = 20
    kn = KaNet(exer_n=E, student_n=S, knowledge_n=K, mf_type="gmf", dim=dim).double()
    kn.eval()
    nn.BCELoss()(kn(u, it, torch.as_tensor(Q).double()[it]), y).backward()
    ge = kn.exercise_emb.weight.grad.detach().numpy()
    rep["KaNCD_structural"] = {
        "masking_term": "e_discrimination * (stat_emb - k_difficulty) * Q  (identical)",
        "has_free_per_cell_difficulty": False,
        "difficulty_is_derived_from": f"exercise_emb (dim={dim}) x knowledge_emb",
        "touched_items_with_nonzero_grad": int((np.abs(ge).sum(1) > 0).sum()),
        "touched_items": int(len(np.unique(it.numpy()))),
        "free_params_NCDM_EK": E * K,
        "free_params_KaNCD_EplusK_d": (E + K) * dim,
    }
    OUT.write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: v for k, v in r.items() if k != "provenance"}, indent=1))
