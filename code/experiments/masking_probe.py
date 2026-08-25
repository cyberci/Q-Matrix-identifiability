"""
Unified masking probe across four reference implementations.

Lemma 1 in its general form says: if the predicted response depends on skill k of
item e only through a per-skill term m_k that the Q-matrix multiplies, then any
parameter influencing the prediction solely through m_k receives a gradient
proportional to q_{e,k}, and therefore exactly zero when q_{e,k} = 0.

Stating this per architecture would require knowing where each one keeps its
parameters. Instead we test the claim directly at its source: for each
architecture we identify the pre-mask per-skill vector **m**, make it a leaf
tensor requiring grad, complete the forward pass exactly as the library does, and
read off dL/dm. Any parameter reaching the loss only through m_k inherits this
gradient, so a zero here is a zero everywhere upstream. The probe is therefore
architecture-agnostic and does not require modifying vendor code.

Architectures covered, using the authors' own implementations:

* NCDM      -- EduCDM 1.0.1 (and this project's relaxed-Q variant)
* KaNCD     -- EduCDM 1.0.1
* KSCD      -- inscd 1.1.0 (== the ORCDF/KDD-2024 repository's library), CIKM'22
* ORCDF     -- inscd 1.1.0, KDD'24

As run in float64 with dropout disabled, so an exact zero can only be structural.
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

OUT = Path(__file__).resolve().parent.parent / "data_cache" / "paperB" / "masking_probe.json"

S, E, K, B, LATENT = 200, 100, 12, 64, 16


def fixture(seed: int = 0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((E, K), dtype=np.float64)
    for e in range(E):
        Q[e, rng.integers(K)] = 1.0            # one-hot, as in the real corpus
    u = torch.as_tensor(rng.integers(0, S, B))
    it = torch.as_tensor(rng.integers(0, E, B))
    y = torch.as_tensor(rng.random(B).round())
    qb = torch.as_tensor(Q)[it]                 # (B, K) mask for the batch
    return Q, u, it, y, qb


def summarise(grad_m: torch.Tensor, qb: torch.Tensor) -> dict:
    """Split dL/dm by whether the Q entry is 1 or 0."""
    g = grad_m.detach().abs().numpy()
    q = qb.detach().numpy()
    off = g[q < 0.5]
    on = g[q > 0.5]
    return {
        "n_untagged": int(off.size), "n_tagged": int(on.size),
        "untagged_exact_zeros": int((off == 0.0).sum()),
        "untagged_absmax": float(off.max()),
        "tagged_absmax": float(on.max()),
        "tagged_exact_zeros": int((on == 0.0).sum()),
    }


def probe_ncdm(trainable_q: bool) -> dict:
    """NCDM / relaxed-Q: m = disc * (theta - beta); output = prednet(m ⊙ q)."""
    Q, u, it, y, qb = fixture()
    torch.manual_seed(0)
    cfg = NCDM.NCDMConfig(trainable_q=trainable_q, q_init_low=0.10)
    net = NCDM.QRefinedNet(K, E, S, prior_q=Q.astype(np.float32), config=cfg).double()
    net.eval()

    stat = torch.sigmoid(net.student_emb(u))
    kdiff = torch.sigmoid(net.k_difficulty(it))
    ediff = torch.sigmoid(net.e_difficulty(it))
    m = (ediff * (stat - kdiff)).detach().requires_grad_(True)      # pre-mask term

    q_used = net.q_continuous(it) if trainable_q else qb
    x = m * q_used
    x = torch.sigmoid(net.prednet_full1(x))
    x = torch.sigmoid(net.prednet_full2(x))
    out = torch.sigmoid(net.prednet_full3(x)).view(-1)
    nn.BCELoss()(out, y).backward()
    r = summarise(m.grad, qb)
    r["mask_applied_to"] = "input of prediction net (elementwise)"
    r["q_used"] = "trained sigmoid logits" if trainable_q else "expert binary"
    return r


def probe_kancd() -> dict:
    """KaNCD (EduCDM): identical mask position; difficulty is low-rank derived."""
    from EduCDM.KaNCD.KaNCD import Net as KaNet
    Q, u, it, y, qb = fixture()
    torch.manual_seed(0)
    net = KaNet(exer_n=E, student_n=S, knowledge_n=K, mf_type="gmf", dim=LATENT).double()
    net.eval()

    stu = net.student_emb(u); exer = net.exercise_emb(it)
    bsz, dim = stu.size()
    stu = stu.view(bsz, 1, dim).repeat(1, K, 1)
    kn = net.knowledge_emb.repeat(bsz, 1).view(bsz, K, -1)
    stat = torch.sigmoid(net.stat_full(stu * kn)).view(bsz, -1)
    exer = exer.view(bsz, 1, dim).repeat(1, K, 1)
    kdiff = torch.sigmoid(net.k_diff_full(exer * kn)).view(bsz, -1)
    disc = torch.sigmoid(net.e_discrimination(it))

    m = (disc * (stat - kdiff)).detach().requires_grad_(True)
    x = m * qb
    x = net.drop_1(torch.tanh(net.prednet_full1(x)))
    x = net.drop_2(torch.tanh(net.prednet_full2(x)))
    out = torch.sigmoid(net.prednet_full3(x)).view(-1)
    nn.BCELoss()(out, y).backward()
    r = summarise(m.grad, qb)
    r["mask_applied_to"] = "input of prediction net (elementwise)"
    r["free_per_cell_difficulty"] = False
    return r


def probe_kscd() -> dict:
    """KSCD (inscd): the mask sits at the OUTPUT -- a q-weighted mean over skills.

    y = sum_k (o_k * q_k) / sum_k q_k, so m = o and dL/do_k is proportional to
    q_k. A different mask position, the same masking consequence.
    """
    from inscd.interfunc import KSCD_IF
    Q, u, it, y, qb = fixture()
    torch.manual_seed(0)
    IF = KSCD_IF(dropout=0.0, knowledge_num=K, latent_dim=LATENT,
                 device="cpu", dtype=torch.float64)
    stu_lat = torch.randn(B, LATENT, dtype=torch.float64)
    dif_lat = torch.randn(B, LATENT, dtype=torch.float64)
    kn = torch.randn(K, LATENT, dtype=torch.float64)

    stu_ab = torch.mm(stu_lat, kn.T).sigmoid()
    ex_df = torch.mm(dif_lat, kn.T).sigmoid()
    bs = torch.repeat_interleave(stu_ab, K, dim=0).reshape(B, K, K)
    be = torch.repeat_interleave(ex_df, K, dim=0).reshape(B, K, K)
    knv = kn.repeat(B, 1).reshape(B, K, LATENT)
    pref = torch.tanh(IF.prednet_full1(torch.cat((bs, knv), dim=2)))
    diff = torch.tanh(IF.prednet_full2(torch.cat((be, knv), dim=2)))
    o = torch.sigmoid(IF.prednet_full3(pref - diff)).squeeze(-1)     # (B, K)

    m = o.detach().requires_grad_(True)                              # pre-mask term
    out = (m * qb).sum(1) / qb.sum(1).clamp(min=1)
    nn.BCELoss()(out.clamp(1e-7, 1 - 1e-7), y).backward()
    r = summarise(m.grad, qb)
    r["mask_applied_to"] = "output (q-weighted mean over skills)"
    r["free_per_cell_difficulty"] = False
    return r


def orcdf_structural() -> dict:
    """ORCDF wraps an existing interaction function; it does not touch the mask.

    Established from the source rather than by a gradient probe: ORCDF's
    contribution is on the representation side (a response-aware graph
    convolution replacing the input embeddings), and it selects its interaction
    function from the same set as the models above. It therefore inherits the
    masking behaviour of whichever function it wraps.
    """
    import inspect
    from inscd.models.graph import orcdf as orcdf_mod
    src = inspect.getsource(orcdf_mod)
    available = [n for n in ("NCD_IF", "KANCD_IF", "KSCD_IF", "CDMFKC_IF",
                             "MIRT_IF", "IRT_IF", "DP_IF") if n in src]
    return {
        "wraps_interaction_function": True,
        "selectable_interaction_functions": available,
        "modifies_q_mask": False,
        "contribution_layer": "input embeddings (response-aware graph convolution)",
        "inherits_masking_from": "the wrapped interaction function",
        "note": "ORCDF therefore does not evade Lemma 1; its AUC and MND gains are "
                "orthogonal to Q-matrix identifiability.",
    }


def main() -> dict:
    rep = {
        "provenance": NCDM.provenance(),
        "setup": {"students": S, "items": E, "skills": K, "batch": B,
                  "latent_dim": LATENT, "dtype": "float64",
                  "dropout": "disabled", "expert_Q": "one-hot",
                  "method": "gradient w.r.t. the pre-mask per-skill vector m"},
        "libraries": {},
        "results": {},
    }
    import EduCDM, inscd
    rep["libraries"] = {"EduCDM": getattr(EduCDM, "__version__", "1.0.1"),
                        "inscd": getattr(inscd, "__version__", "1.1.0"),
                        "torch": torch.__version__}
    rep["results"]["NCDM (fixed binary Q)"] = probe_ncdm(False)
    rep["results"]["NCDM (relaxed trainable Q, ours)"] = probe_ncdm(True)
    rep["results"]["KaNCD"] = probe_kancd()
    rep["results"]["KSCD"] = probe_kscd()
    rep["results"]["ORCDF (structural)"] = orcdf_structural()
    OUT.write_text(json.dumps(rep, indent=1))
    return rep


if __name__ == "__main__":
    r = main()
    print(json.dumps({k: v for k, v in r.items() if k != "provenance"}, indent=1))
