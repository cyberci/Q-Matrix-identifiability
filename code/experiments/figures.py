"""
Manuscript figures 

"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PB = ROOT / "data_cache" / "paperB"
NC = ROOT / "data_cache" / "ncdm"
FIG = ROOT / "articles_output" / "B - IEEE TLT" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.4,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.2, "lines.markersize": 4,
})
S1, S2 = 3.5, 7.1
C = {"aff": "#5C6BC0", "beh": "#E53935", "ok": "#2E7D32",
     "warn": "#F57C00", "neut": "#616161", "chance": "#9E9E9E"}


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("  wrote", name)


# ---------------------------------------------------------------- F1
def f1_architecture():
    """Fixed-Q vs relaxed-Q, with the masked gradient path made visible."""
    fig, axes = plt.subplots(1, 2, figsize=(S2, 2.5))
    for ax, mode in zip(axes, ("fixed", "relaxed")):
        ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
        box = dict(boxstyle="round,pad=0.25", fc="#ECEFF1", ec="#546E7A", lw=0.8)
        ax.text(1.2, 5.2, "θ$_s$ = σ(h$_s$)", ha="center", bbox=box, fontsize=7)
        ax.text(1.2, 3.8, "β$_e$ = σ(d$_e$)", ha="center", bbox=box, fontsize=7)
        ax.text(1.2, 2.4, "γ$_e$", ha="center", bbox=box, fontsize=7)
        qbox = dict(boxstyle="round,pad=0.25",
                    fc="#FFCDD2" if mode == "fixed" else "#C8E6C9",
                    ec=C["beh"] if mode == "fixed" else C["ok"], lw=1.1)
        ax.text(1.2, 0.9, "Q ∈ {0,1}" if mode == "fixed" else "Q̃ = σ(Λ)",
                ha="center", bbox=qbox, fontsize=7)
        ax.text(4.3, 3.1, "x = γ$_e$(θ$_s$−β$_e$)\n⊙ q$_e$", ha="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="#FFF9C4", ec="#F9A825", lw=0.8),
                fontsize=7)
        ax.text(7.0, 3.1, "PosLinear\n512 / 256 / 1", ha="center",
                bbox=dict(boxstyle="round,pad=0.3", fc="#ECEFF1", ec="#546E7A", lw=0.8),
                fontsize=7)
        ax.text(9.3, 3.1, "ŷ", ha="center", bbox=box, fontsize=7)
        for y in (5.2, 3.8, 2.4, 0.9):
            ax.annotate("", xy=(3.4, 3.1), xytext=(2.2, y),
                        arrowprops=dict(arrowstyle="->", lw=0.6, color="#546E7A"))
        ax.annotate("", xy=(6.1, 3.1), xytext=(5.2, 3.1),
                    arrowprops=dict(arrowstyle="->", lw=0.6, color="#546E7A"))
        ax.annotate("", xy=(8.9, 3.1), xytext=(7.9, 3.1),
                    arrowprops=dict(arrowstyle="->", lw=0.6, color="#546E7A"))
        # backward path to the per-skill difficulty
        col = C["beh"] if mode == "fixed" else C["ok"]
        ax.annotate("", xy=(2.2, 3.5), xytext=(4.3, 2.2),
                    arrowprops=dict(arrowstyle="->", lw=1.1, color=col,
                                    linestyle="--", connectionstyle="arc3,rad=0.3"))
        ax.text(3.3, 1.6, "∂L/∂d$_{e,k}$ = 0\nwhere q$_{e,k}$=0" if mode == "fixed"
                else "∂L/∂d$_{e,k}$ ≠ 0\nfor every cell",
                ha="center", fontsize=6.5, color=col)
        ax.text(5.0, 5.6, "(a) fixed binary Q — masked" if mode == "fixed"
                else "(b) relaxed Q — unmasked", ha="center", fontsize=8, weight="bold")
    save(fig, "F1_architecture")


# ---------------------------------------------------------------- F2
def f2_initialiser_band():
    """What an untrained per-skill difficulty cell looks like."""
    fig, ax = plt.subplots(figsize=(S1, 2.2))
    sd = 0.006518
    w = np.random.default_rng(0).normal(0, sd, 200_000)
    ax.hist(1 / (1 + np.exp(-w)), bins=120, color=C["beh"], alpha=0.75,
            label="untrained cell: σ(Xavier), sd = 0.006518")
    kd = pd.read_parquet(NC / "k_difficulty.parquet")
    vals = kd.select_dtypes("number").to_numpy().ravel()
    vals = vals[np.isfinite(vals)]
    ax2 = ax.twinx()
    ax2.hist(vals, bins=120, color=C["ok"], alpha=0.5,
             label="trained cell (relaxed Q)")
    ax2.set_ylabel("trained (count)"); ax2.grid(False)
    ax.set_xlabel("per-skill difficulty  β$_{e,k}$")
    ax.set_ylabel("untrained (count)")
    ax.set_xlim(0.2, 0.8)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", frameon=False,
              bbox_to_anchor=(0.5, 1.28))
    ax.axvspan(0.4951, 0.5049, color=C["beh"], alpha=0.12)
    save(fig, "F2_initialiser_band")


# ---------------------------------------------------------------- F3
def f3_rho_transition():
    """The criterion: recovery against observations per cell."""
    runs = json.load(open(PB / "e1_rho_sweep.json"))["runs"]
    fig, ax = plt.subplots(figsize=(S1, 2.5))
    for K, col, mk in ((30, C["ok"], "o"), (10, C["warn"], "s"), (5, C["neut"], "^")):
        g = defaultdict(list)
        for v in runs.values():
            if v["K"] == K:
                g[v["rho"]].append(v["seen"]["cell_auc"])
        rho = np.array(sorted(g))
        m = np.array([np.mean(g[r]) for r in rho])
        sd = np.array([np.std(g[r]) for r in rho])
        ax.errorbar(rho, m, yerr=sd, color=col, marker=mk, capsize=2,
                    label=f"K = {K}")
    ax.axhline(0.5, color=C["chance"], ls=":", lw=1)
    ax.text(0.98, 0.502, "chance", fontsize=6.5, color=C["chance"],
            transform=ax.get_yaxis_transform(), ha="right", va="bottom")
    for x, lab, col in ((0.29, "0.29\nfull grid", C["beh"]),
                        (5.06, "5.06\nanalytic sample", C["aff"])):
        ax.axvline(x, color=col, ls="--", lw=0.9)
        ax.text(x * 1.1, 0.457, lab, fontsize=6, color=col, va="bottom")
    ax.axvspan(25, 150, color=C["neut"], alpha=0.10)
    ax.text(61, 0.667, "literature\n(synthetic)", fontsize=6,
            color=C["neut"], ha="center", va="top")
    ax.set_xscale("log")
    ax.set_xlabel("observations per Q-matrix cell,  ρ = N/(EK)")
    ax.set_ylabel("held-out cell AUC")
    ax.set_ylim(0.45, 0.68)
    ax.legend(frameon=False, loc="upper left")
    save(fig, "F3_rho_transition")


# ---------------------------------------------------------------- F4
def f4_lambda_collapse():
    """The sparsity penalty is a cliff, not a dial."""
    lam = np.array([1e-4, 1e-3, 1e-2])
    auc = np.array([0.7009, 0.6983, 0.6930])
    qt = np.array([0.984, 0.980, 0.106])
    qu = np.array([0.630, 0.531, 0.017])
    conf = np.array([9178, 9175, 272]); disc = np.array([181279, 147688, 0])
    fig, axes = plt.subplots(1, 3, figsize=(S2, 2.1))
    axes[0].plot(lam, auc, "o-", color=C["aff"]); axes[0].set_ylabel("test AUC")
    axes[1].plot(lam, qt, "o-", color=C["ok"], label="tagged")
    axes[1].plot(lam, qu, "s-", color=C["warn"], label="untagged")
    axes[1].set_ylabel("mean learned q"); axes[1].legend(frameon=False)
    axes[2].plot(lam, conf, "o-", color=C["ok"], label="confirmed")
    axes[2].plot(lam, disc, "s-", color=C["warn"], label="discovered")
    axes[2].set_yscale("symlog"); axes[2].set_ylabel("cells")
    axes[2].legend(frameon=False)
    for ax, lab in zip(axes, ("(a)", "(b)", "(c)")):
        ax.set_xscale("log"); ax.set_xlabel("λ$_q$")
        ax.axvline(1e-3, color=C["neut"], ls="--", lw=0.8)
        ax.text(0.02, 0.93, lab, transform=ax.transAxes, fontsize=8, weight="bold")
    save(fig, "F4_lambda_collapse")


# ---------------------------------------------------------------- F5
def f5_lrq_tradeoff():
    """Predictive fit is maximised exactly where nothing is learned about Q."""
    lr = [0.002, 0.01, 0.05]
    auc = [0.7040, 0.6995, 0.6983]
    disc = [0, 3429, 147688]
    fig, ax = plt.subplots(figsize=(S1, 2.3))
    ax.plot(disc, auc, "-", color=C["neut"], lw=0.9, zorder=1)
    for d, a, l in zip(disc, auc, lr):
        ax.scatter(d, a, s=45, color=C["aff"], zorder=3)
        ax.annotate(f"lr$_q$={l}", (d, a), textcoords="offset points",
                    xytext=(6, 5), fontsize=6.5)
    ax.axhline(0.6876, color=C["beh"], ls="--", lw=0.9)
    ax.text(2e3, 0.6881, "fixed binary Q baseline", fontsize=6.5, color=C["beh"])
    ax.set_xscale("symlog"); ax.set_xlabel("untagged cells discovered (q > 0.5)")
    ax.set_ylabel("test AUC"); ax.set_ylim(0.686, 0.706)
    save(fig, "F5_lrq_tradeoff")


# ---------------------------------------------------------------- F6
def f6_training_dynamics():
    """Q̃ expands, then the L1 term contracts it while the loss keeps falling."""
    meta = json.load(open(NC / "ncdm_meta.json"))
    h = meta["history"]
    ep = np.arange(1, len(h) + 1)
    bce = [x["bce"] for x in h]; l1 = [x["l1"] for x in h]
    fig, ax = plt.subplots(figsize=(S1, 2.3))
    ax.plot(ep, bce, "o-", color=C["aff"], label="training BCE")
    ax.set_xlabel("epoch"); ax.set_ylabel("BCE", color=C["aff"])
    ax.tick_params(axis="y", colors=C["aff"])
    ax2 = ax.twinx()
    ax2.plot(ep, l1, "s-", color=C["ok"], label="mean |Q̃|")
    ax2.set_ylabel("mean |Q̃|", color=C["ok"]); ax2.tick_params(axis="y", colors=C["ok"])
    ax2.grid(False)
    k = int(np.argmax(l1))
    ax2.annotate("peak, then sparsifies", (ep[k], l1[k]),
                 textcoords="offset points", xytext=(12, -4), fontsize=6.5, color=C["ok"])
    save(fig, "F6_training_dynamics")


# ---------------------------------------------------------------- F7
def f7_rank_distribution():
    """Why hit@1 and mean rank must be read together."""
    d = json.load(open(PB / "recovery_detail_1000.json"))
    r = np.array(d["ranks"]); K = d["protocol"]["n_skills"]
    fig, ax = plt.subplots(figsize=(S1, 2.3))
    ax.hist(r, bins=np.arange(0.5, K + 1.5), color=C["aff"], alpha=0.85,
            label="observed")
    ax.axhline(len(r) / K, color=C["chance"], ls=":", lw=1.2,
               label="uniform (chance)")
    ax.axvline(r.mean(), color=C["beh"], ls="--", lw=1,
               label=f"mean rank {r.mean():.1f}")
    ax.axvline((K + 1) / 2, color=C["neut"], ls="-.", lw=1,
               label=f"chance mean {(K+1)/2:.1f}")
    ax.set_xlabel(f"rank of the hidden expert skill among K = {K}")
    ax.set_ylabel("held-out items")
    ax.legend(frameon=False, fontsize=6.2)
    save(fig, "F7_rank_distribution")


# ---------------------------------------------------------------- F8
def f8_convergent_validity():
    """The latent parameters recover the observables they represent."""
    ab = pd.read_parquet(NC / "abilities.parquet")
    at = pd.read_parquet(NC / "attempts.parquet")
    us = pd.read_parquet(NC / "user_stats.parquet")
    it = pd.read_parquet(NC / "item_stats.parquet")
    kd = pd.read_parquet(NC / "k_difficulty.parquet")
    pq = pd.read_parquet(NC / "prior_q.parquet")

    skill_cols = [c for c in ab.columns if c in kd.columns and c in pq.columns]
    A = ab[skill_cols].to_numpy(float); T = at[skill_cols].to_numpy(float)
    theta = np.where(T > 0, A, np.nan)
    theta_mean = np.nanmean(theta, axis=1)
    solve = us.sort_values("uid")["solve_rate"].to_numpy(float)

    Kd = kd[skill_cols].to_numpy(float); P = pq[skill_cols].to_numpy(float) > 0.5
    beta_tag = np.where(P, Kd, np.nan)
    beta_tag = np.nanmean(beta_tag, axis=1)
    idiff = 1.0 - it.sort_values("item_id")["solve_rate"].to_numpy(float)

    fig, axes = plt.subplots(1, 2, figsize=(S2, 2.6))
    for ax, (x, y, xl, yl, lab) in zip(axes, [
        (solve, theta_mean, "observed student solve rate", "mean θ over attempted skills", "(a)"),
        (idiff, beta_tag, "observed item difficulty (1 − solve rate)",
         "learned β on the tagged skill", "(b)")]):
        ok = np.isfinite(x) & np.isfinite(y)
        ax.scatter(x[ok], y[ok], s=1.5, alpha=0.12, color=C["aff"],
                   edgecolors="none", rasterized=True)
        r = np.corrcoef(x[ok], y[ok])[0, 1]
        ax.set_xlabel(xl); ax.set_ylabel(yl)
        ax.text(0.03, 0.93, f"{lab}  r = {r:.4f}   n = {ok.sum():,}",
                transform=ax.transAxes, fontsize=7)
    save(fig, "F8_convergent_validity")


# ---------------------------------------------------------------- F9
def f9_initialiser_sensitivity():
    """Discovery count and recovery move in opposite directions."""
    runs = json.load(open(PB / "e4_qinit.json"))["runs"]
    fig, axes = plt.subplots(1, 2, figsize=(S2, 2.6), sharex=True, sharey=True)
    for ax, regime, rho in zip(axes, ("headline", "ablation"), (5.06, 1.45)):
        g = defaultdict(list)
        for v in runs.values():
            if v["regime"] == regime:
                g[v["q_init_low"]].append(v)
        q = np.array(sorted(g))
        disc = np.array([np.mean([x["discovery_rate"] for x in g[k]]) for k in q])
        cell = np.array([np.mean([x["recovery"]["cell_auc"] for x in g[k]]) for k in q])
        auc = np.array([np.mean([x["test_auc"] for x in g[k]]) for k in q])
        ax.plot(q, disc, "s-", color=C["warn"], label="“discovered” share")
        ax.plot(q, cell, "o-", color=C["ok"], label="held-out cell AUC")
        ax.axhline(0.5, color=C["chance"], ls=":", lw=1)
        ax2 = ax.twinx()
        ax2.plot(q, auc, "^--", color=C["aff"], lw=1, label="test AUC")
        # Both panels share one test-AUC range so that a flat series reads as flat.
        ax2.set_ylim(0.698, 0.742)
        if regime == "ablation":
            ax2.set_ylabel("test AUC", color=C["aff"], fontsize=7)
            ax2.tick_params(axis="y", colors=C["aff"], labelsize=6.5)
        else:
            ax2.tick_params(axis="y", labelleft=False, labelright=False, length=0)
        ax2.grid(False)
        ax.set_xscale("log"); ax.set_xlabel("q$_{init,low}$")
        ax.set_ylim(0.26, 0.95)
        ax.axvline(0.10, color=C["neut"], ls="--", lw=0.8)
        ax.text(0.104, 0.28, "adopted", fontsize=6, color=C["neut"])
        r = np.corrcoef(disc, cell)[0, 1]
        ax.set_title(f"{regime}   ρ = {rho}   r(disc, cell AUC) = {r:+.3f}", fontsize=7)
        if regime == "headline":
            ax.set_ylabel("share  /  held-out cell AUC")
            h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
            fig.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6.5, ncol=3,
                       loc="lower center", bbox_to_anchor=(0.5, -0.10))
    save(fig, "F9_initialiser_sensitivity")


# ---------------------------------------------------------------- F10
def f10_recovery_vs_steps():
    """Recovery peaks early and then decays as the L1 term sparsifies Q̃."""
    pts = []
    for f in sorted(PB.glob("recovery_detail_*.json")):
        d = json.load(open(f))
        pts.append((d["protocol"]["steps"], d["hit1"], d["mean_rank"]))
    pts.sort()
    st = np.array([p[0] for p in pts]); h1 = np.array([p[1] for p in pts])
    mr = np.array([p[2] for p in pts])
    fig, ax = plt.subplots(figsize=(S1, 2.3))
    ax.plot(st, h1, "o-", color=C["ok"], label="hit@1 (this protocol)")
    ax.scatter([4090], [0.1144], marker="*", s=90, color=C["beh"], zorder=4,
               label="published 10-epoch run")
    ax.axhline(1 / 30, color=C["chance"], ls=":", lw=1)
    ax.text(430, 0.042, "chance", fontsize=6.5, color=C["chance"])
    ax.set_xlabel("optimiser steps"); ax.set_ylabel("hit@1")
    ax.set_xscale("log")
    ax2 = ax.twinx()
    ax2.plot(st, mr, "s--", color=C["warn"], lw=1, label="mean rank")
    ax2.scatter([4090], [14.89], marker="*", s=70, color=C["warn"], alpha=0.6)
    ax2.axhline(15.5, color=C["neut"], ls="-.", lw=0.8)
    ax2.set_ylabel("mean rank", color=C["warn"]); ax2.grid(False)
    ax2.tick_params(axis="y", colors=C["warn"])
    h1_, l1_ = ax.get_legend_handles_labels(); h2_, l2_ = ax2.get_legend_handles_labels()
    ax.legend(h1_ + h2_, l1_ + l2_, frameon=False, fontsize=6.2, loc="center right")
    save(fig, "F10_recovery_vs_steps")


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["1","2","3","4","5","6","7","8","9","10"]
    fns = {"1": f1_architecture, "2": f2_initialiser_band, "3": f3_rho_transition,
           "4": f4_lambda_collapse, "5": f5_lrq_tradeoff, "6": f6_training_dynamics,
           "7": f7_rank_distribution, "8": f8_convergent_validity,
           "9": f9_initialiser_sensitivity, "10": f10_recovery_vs_steps}
    for k in which:
        print("F" + k)
        fns[k]()
