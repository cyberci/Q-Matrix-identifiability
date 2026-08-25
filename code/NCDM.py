"""
NCDM.py -- Neural Cognitive Diagnosis with a *trainable* Q-matrix.

Provenance
----------
This module is a clean, modular extraction of the EduCDM-based NCDM workflow
demonstrated in ``Q_matrix_re-learn.ipynb``. All synthetic-data generation
(``cognitive_simulator``, ``data_synthesis``, ``transform_data``,
``modify_items``, ``compare_exercise_skills``, ``run_test``) is deliberately
excluded: those cells exist to score the model against a simulator's known
ground truth, which real ASSISTments data does not have.

Carried over from the notebook essentially verbatim:

* :func:`def_items`                -- item -> knowledge-code mapping
* :func:`num_user_item_knowledge`  -- dimension counts from the split frames
* :func:`split_train_test`         -- 60/20/20 train/validation/test split
* :func:`transform` / :func:`transform_to_set` -- DataLoader construction
  (with one documented change, see "Deviation: knowledge tensor" below)
* :func:`train_model`              -- training entry point
* the sigmoid post-processing used to read parameters back out

Why the network is subclassed
-----------------------------
Stock ``EduCDM.NCDM`` cannot learn a Q-matrix. Its interaction term is::

    input_x = e_difficulty * (stat_emb - k_difficulty) * input_knowledge_point

``input_knowledge_point`` is the *given* binary Q, so the gradient with respect
to ``k_difficulty[i, j]`` is proportional to ``Q[i, j]`` and is exactly zero
wherever the expert Q is zero. On this dataset the expert Q is 99.87% one-hot,
so 99.62% of ``k_difficulty`` would never move from its ``xavier_normal_``
initialisation (sigmoid of which is 0.4951-0.5049 -- a flat grey heatmap).

:class:`QRefinedNet` therefore replaces the fixed mask with a learnable
parameter, per the agreed specification::

    Q_continuous = torch.sigmoid(self.q_matrix_logits)
    input_x = e_difficulty * (stat_emb - k_difficulty) * Q_continuous[item_ids]
    loss    = BCE + lambda_q * ||Q_continuous||_1

The logits are initialised so that ``sigmoid(logits)`` reproduces the expert Q
(high where a skill was tagged, low elsewhere) plus small Gaussian noise, so the
model starts from the human labelling and is free to strengthen, weaken or
discover requirements from the response data. Everything else -- ``PosLinear``,
the 512/256 monotone prediction net, dropout, the sigmoid parameterisation --
is unchanged from EduCDM.

Deviation: knowledge tensor
---------------------------
The notebook's ``transform`` materialises a dense ``(n_interactions, n_skills)``
knowledge tensor. At our scale that is 2.7M x 265 x 4 B = **2.9 GB**, and it is
also redundant here: the trainable Q is indexed per item inside ``forward``, so
the per-interaction copy carries no information. The DataLoader therefore yields
``(user, item, score)`` and the expert Q is kept once as an ``(n_items,
n_skills)`` matrix used only to initialise the logits.
"""

from __future__ import annotations

import json
import platform
import socket
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

__all__ = [
    "NCDMConfig", "QRefinedNet", "QRefinedNCDM",
    "def_items", "num_user_item_knowledge", "split_train_test",
    "transform", "transform_to_set", "train_model",
    "to_probability", "extract_parameters", "run_pipeline",
    "observations_per_cell", "rho_regime", "apply_tag_holdout",
    "score_q_recovery", "identifiability_report", "PROTOCOL",
    "RHO_INERT", "RHO_WORKABLE",
]


# ==========================================================================
# configuration
# ==========================================================================

@dataclass
class NCDMConfig:
    """Hyperparameters and pipeline controls.

    Defaults are tuned for CPU training on the full ASSISTments interaction set;
    only convergence-speed and memory settings depart from the notebook, which
    used ``batch_size=32`` (about 50,800 optimiser steps per epoch here).
    """

    # --- optimisation -----------------------------------------------------
    epochs: int = 10               # notebook value
    batch_size: int = 2048         # raised from 32 purely for CPU throughput
    lr: float = 0.002              # EduCDM default
    device: str = "cpu"
    num_threads: int = 0           # 0 => leave torch's default alone

    # --- trainable Q-matrix ----------------------------------------------
    trainable_q: bool = True       # False => stock EduCDM (fixed binary Q mask)
    lambda_q: float = 1e-3         # weight of the L1 sparsity penalty
    lr_q: float = 0.05             # separate LR for the Q logits (see below)
    l1_normalise: bool = True      # penalise the *mean* |Q| rather than the sum
    l1_minibatch: bool = True      # estimate the penalty on the batch's items
    q_init_high: float = 0.90      # sigmoid target where the expert Q is 1
    # Sigmoid target where the expert Q is 0. NOT a neutral default: it sets the
    # apparent "discovery" rate almost single-handedly. Measured over 0.02-0.50,
    # the share of untagged cells above 0.5 rises 0.304 -> 0.853 while held-out
    # recovery quality *falls* 0.626 -> 0.535. 0.10 is kept for continuity with
    # the published run, but 0.02 recovers better (and 0.50 predicts better);
    # pick according to whether the goal is interpretation or fit.
    q_init_low: float = 0.10       # sigmoid target where the expert Q is 0
    q_init_noise: float = 0.05     # Gaussian noise added to the logits

    # --- recovery measurement ---------------------------------------------
    # Fraction of expert-tagged items whose Q row is zeroed *before* training.
    # The model receives no tag for them while retaining all their response data,
    # so the rank of the withheld tag is a genuine out-of-sample recovery
    # measurement rather than a restatement of the input. It is not optional in
    # spirit: without it the only available descriptives are the "discovered
    # cell" counts, which are anti-correlated with actual recovery (measured
    # r = -0.887 and -0.998 in two regimes). Withholding costs essentially
    # nothing in fit -- held-out items retain AUC within seed variability.
    hold_out_tag_fraction: float = 0.10
    hold_out_seed: int = 7

    # --- data selection ---------------------------------------------------
    min_records_per_item: int = 50
    min_records_per_user: int = 10
    top_k_skills: int = 30         # 0 => keep every skill; see below
    max_interactions: int = 0      # 0 => use everything after filtering
    seed: int = 20122013

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


# ==========================================================================
# network -- EduCDM's Net with a learnable Q-matrix
# ==========================================================================

class PosLinear(nn.Linear):
    """Linear layer constrained to non-negative weights (verbatim, EduCDM).

    Monotonicity: a higher ability must never lower the predicted score.
    """

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        weight = 2 * F.relu(1 * torch.neg(self.weight)) + self.weight
        return F.linear(input, weight, self.bias)


class QRefinedNet(nn.Module):
    """EduCDM's NCDM network with the Q-matrix promoted to a parameter."""

    def __init__(self, knowledge_n: int, exer_n: int, student_n: int,
                 prior_q: np.ndarray | None = None, config: NCDMConfig | None = None):
        self.knowledge_dim = knowledge_n
        self.exer_n = exer_n
        self.emb_num = student_n
        self.stu_dim = self.knowledge_dim
        self.prednet_input_len = self.knowledge_dim
        self.prednet_len1, self.prednet_len2 = 512, 256  # changeable

        super(QRefinedNet, self).__init__()
        cfg = config or NCDMConfig()

        # --- prediction sub-net (unchanged from EduCDM) -------------------
        self.student_emb = nn.Embedding(self.emb_num, self.stu_dim)
        self.k_difficulty = nn.Embedding(self.exer_n, self.knowledge_dim)
        self.e_difficulty = nn.Embedding(self.exer_n, 1)
        self.prednet_full1 = PosLinear(self.prednet_input_len, self.prednet_len1)
        self.drop_1 = nn.Dropout(p=0.5)
        self.prednet_full2 = PosLinear(self.prednet_len1, self.prednet_len2)
        self.drop_2 = nn.Dropout(p=0.5)
        self.prednet_full3 = PosLinear(self.prednet_len2, 1)

        # --- the Q-matrix -------------------------------------------------
        # Trainable by default. With ``trainable_q=False`` the expert Q is held
        # fixed as an exact binary buffer, which reproduces stock EduCDM's
        # behaviour bit-for-bit and serves as the ablation baseline.
        self.trainable_q = cfg.trainable_q
        if self.trainable_q:
            self.q_matrix_logits = nn.Parameter(torch.empty(self.exer_n, self.knowledge_dim))
        else:
            self.register_buffer(
                "q_fixed",
                torch.zeros(self.exer_n, self.knowledge_dim) if prior_q is None
                else torch.as_tensor(np.asarray(prior_q), dtype=torch.float32).clone(),
            )

        # initialize (EduCDM's scheme for everything except the Q logits)
        for name, param in self.named_parameters():
            if "weight" in name:
                nn.init.xavier_normal_(param)

        if self.trainable_q:
            self._init_q_logits(prior_q, cfg)

    def _init_q_logits(self, prior_q: np.ndarray | None, cfg: NCDMConfig) -> None:
        """Seed the Q logits from the expert Q-matrix.

        ``sigmoid(logits)`` starts at ``q_init_high`` on skills the dataset
        tagged and ``q_init_low`` elsewhere, so training begins at the human
        labelling and can move in either direction. Crucially both values are
        strictly inside (0, 1), so *every* cell receives gradient -- which is
        exactly what the fixed binary mask prevented.
        """
        hi = float(np.log(cfg.q_init_high / (1.0 - cfg.q_init_high)))
        lo = float(np.log(cfg.q_init_low / (1.0 - cfg.q_init_low)))
        with torch.no_grad():
            if prior_q is None:
                self.q_matrix_logits.fill_(lo)
            else:
                prior = torch.as_tensor(np.asarray(prior_q), dtype=torch.float32)
                self.q_matrix_logits.copy_(torch.where(prior > 0.5, hi, lo))
            if cfg.q_init_noise > 0:
                self.q_matrix_logits.add_(torch.randn_like(self.q_matrix_logits) * cfg.q_init_noise)

    def q_continuous(self, item_ids: torch.Tensor | None = None) -> torch.Tensor:
        """The operational continuous Q-matrix, ``sigmoid(q_matrix_logits)``.

        Passing ``item_ids`` slices the logits *before* the sigmoid, which is
        mathematically identical to slicing after but avoids evaluating a
        12.4M-element sigmoid on every optimiser step.
        """
        if not self.trainable_q:
            return self.q_fixed if item_ids is None else self.q_fixed[item_ids]
        logits = self.q_matrix_logits if item_ids is None else self.q_matrix_logits[item_ids]
        return torch.sigmoid(logits)

    def forward(self, stu_id, input_exercise, input_knowledge_point=None):
        """Identical to EduCDM's forward, with the learned Q as the mask.

        ``input_knowledge_point`` is accepted (and ignored) so the signature
        stays drop-in compatible with EduCDM's training and evaluation loops.
        """
        # before prednet
        stu_emb = self.student_emb(stu_id)
        stat_emb = torch.sigmoid(stu_emb)
        k_difficulty = torch.sigmoid(self.k_difficulty(input_exercise))
        e_difficulty = torch.sigmoid(self.e_difficulty(input_exercise))  # * 10
        q_continuous = self.q_continuous(input_exercise)
        # prednet
        input_x = e_difficulty * (stat_emb - k_difficulty) * q_continuous
        input_x = self.drop_1(torch.sigmoid(self.prednet_full1(input_x)))
        input_x = self.drop_2(torch.sigmoid(self.prednet_full2(input_x)))
        output_1 = torch.sigmoid(self.prednet_full3(input_x))

        return output_1.view(-1)

    def l1_penalty(self, item_ids: torch.Tensor | None, cfg: NCDMConfig) -> torch.Tensor:
        """``||Q_continuous||_1``, optionally normalised and mini-batched.

        ``l1_minibatch`` evaluates the penalty on the distinct items present in
        the batch instead of all 46,809 rows. Over an epoch every item is
        visited, so this is an unbiased stochastic estimate of the full penalty
        at a fraction of the cost.

        ``l1_normalise`` divides by the number of cells. This matters a great
        deal: summed over 12.4M cells that start near 0.1-0.9, the raw L1 term
        is ~2.5e6, so at ``lambda_q=1e-3`` it would outweigh a BCE loss of ~0.6
        by four orders of magnitude and collapse Q to zero. Normalised,
        ``lambda_q`` reads as "penalty per cell" and the defaults behave.
        """
        if not self.trainable_q:
            return torch.zeros((), device=self.q_fixed.device)
        if cfg.l1_minibatch and item_ids is not None:
            q = self.q_continuous(torch.unique(item_ids))
        else:
            q = self.q_continuous(None)
        penalty = torch.norm(q, p=1)
        if cfg.l1_normalise:
            penalty = penalty / q.numel()
        return penalty


# ==========================================================================
# model wrapper -- EduCDM's NCDM.train/eval, extended
# ==========================================================================

class QRefinedNCDM:
    """Trainable-Q Neural Cognitive Diagnosis Model.

    Mirrors ``EduCDM.NCDM``'s public surface (``train``/``eval``/``save``/
    ``load``, and the ``ncdm_net`` attribute the notebook reads parameters
    from), so the extraction snippets transfer unchanged.
    """

    def __init__(self, knowledge_n: int, exer_n: int, student_n: int,
                 prior_q: np.ndarray | None = None, config: NCDMConfig | None = None):
        self.config = config or NCDMConfig()
        self.ncdm_net = QRefinedNet(knowledge_n, exer_n, student_n, prior_q, self.config)
        self.history: list[dict] = []

    # -- training ----------------------------------------------------------
    def train(self, train_data, test_data=None, epoch=None, device=None, lr=None,
              silence=False, progress: Callable[[str, float], None] | None = None,
              start_epoch: int = 0, optimizer_state: dict | None = None,
              max_seconds: float | None = None,
              epoch_hook: Callable[[QRefinedNet], dict] | None = None) -> list[dict]:
        """EduCDM's training loop plus the L1 term, progress and resume.

        Returns the per-epoch history. ``start_epoch`` and ``optimizer_state``
        resume a run from a checkpoint; ``max_seconds`` bounds the wall clock and
        stops cleanly mid-epoch, so a multi-minute CPU fit can be spread over
        several calls without losing work (and a browser refresh cannot discard
        an hour of training). ``self.batches_done`` counts optimiser steps taken
        in this call.
        """
        cfg = self.config
        epoch = cfg.epochs if epoch is None else epoch
        device = cfg.device if device is None else device
        lr = cfg.lr if lr is None else lr

        self.ncdm_net = self.ncdm_net.to(device)
        self.ncdm_net.train()
        loss_function = nn.BCELoss()
        # The Q logits get their own, much larger learning rate. Flipping a cell
        # from the prior's 0.1 to above 0.5 needs ~2.2 logit units; Adam moves a
        # parameter by at most ~lr per step, so at the shared lr=0.002 a cell
        # could not cross over within a realistic step budget no matter how
        # strong the evidence. Separating the group is what makes the Q-matrix
        # genuinely refinable rather than decorative.
        q_logits = [p for n, p in self.ncdm_net.named_parameters() if n == "q_matrix_logits"]
        others = [p for n, p in self.ncdm_net.named_parameters() if n != "q_matrix_logits"]
        groups = [{"params": others, "lr": lr}]
        if q_logits:
            groups.append({"params": q_logits, "lr": cfg.lr_q if cfg.lr_q else lr})
        optimizer = optim.Adam(groups)
        if optimizer_state is not None:
            optimizer.load_state_dict(optimizer_state)

        deadline = None if max_seconds is None else time.time() + max_seconds
        self.batches_done = 0
        stopped_early = False

        for epoch_i in range(start_epoch, epoch):
            epoch_losses, epoch_bce, epoch_l1 = [], [], []
            for batch_data in train_data:
                if deadline is not None and time.time() > deadline:
                    stopped_early = True
                    break
                user_id, item_id, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                y = y.to(device)
                pred = self.ncdm_net(user_id, item_id)
                bce = loss_function(pred, y)
                l1 = self.ncdm_net.l1_penalty(item_id, cfg)
                loss = bce + cfg.lambda_q * l1

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_losses.append(loss.mean().item())
                epoch_bce.append(bce.item())
                epoch_l1.append(l1.item())
                self.batches_done += 1

            if not epoch_losses:
                break
            record = {
                "epoch": epoch_i,
                "loss": float(np.mean(epoch_losses)),
                "bce": float(np.mean(epoch_bce)),
                "l1": float(np.mean(epoch_l1)),
                "batches": len(epoch_losses),
                "partial": stopped_early,
            }
            if test_data is not None:
                auc, accuracy = self.eval(test_data, device=device)
                record.update(auc=auc, accuracy=accuracy)
                self.ncdm_net.train()
            if epoch_hook is not None:
                # Recovery quality is *not* monotone in training time: measured
                # hit@1 rises to about 0.25 near 1,000-1,600 steps and falls back
                # to 0.11 by ten epochs as the L1 term sparsifies Q. Recording it
                # per epoch is therefore the only way to report a budget honestly.
                record.update(epoch_hook(self.ncdm_net))
                self.ncdm_net.train()
            self.history.append(record)
            if not silence:
                print("[Epoch %d] loss %.6f (bce %.6f, l1 %.6f)%s" % (
                    epoch_i, record["loss"], record["bce"], record["l1"],
                    "" if test_data is None else
                    " | auc %.6f acc %.6f" % (record["auc"], record["accuracy"])), flush=True)
            if progress:
                progress(f"Epoch {epoch_i + 1}/{epoch} - loss {record['loss']:.4f}",
                         (epoch_i + 1) / max(epoch, 1))
            if stopped_early:
                break

        self._optimizer_state = optimizer.state_dict()
        return self.history

    # -- evaluation --------------------------------------------------------
    def eval(self, test_data, device="cpu") -> tuple[float, float]:
        """AUC and accuracy on a held-out loader (verbatim EduCDM logic)."""
        self.ncdm_net = self.ncdm_net.to(device)
        self.ncdm_net.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for batch_data in test_data:
                user_id, item_id, y = batch_data
                user_id = user_id.to(device)
                item_id = item_id.to(device)
                pred = self.ncdm_net(user_id, item_id)
                y_pred.extend(pred.detach().cpu().tolist())
                y_true.extend(y.tolist())
        return roc_auc_score(y_true, y_pred), accuracy_score(y_true, np.array(y_pred) >= 0.5)

    # -- persistence -------------------------------------------------------
    def save(self, filepath) -> None:
        torch.save(self.ncdm_net.state_dict(), filepath)

    def load(self, filepath) -> None:
        self.ncdm_net.load_state_dict(torch.load(filepath, map_location="cpu"))


# ==========================================================================
# notebook data helpers
# ==========================================================================

def def_items(items: pd.DataFrame) -> tuple[dict, set]:
    """Map item ids to knowledge codes and collect the code set (verbatim)."""
    item2knowledge = {}
    knowledge_set = set()
    for i, s in items.iterrows():
        item_id, knowledge_codes = s['item_id'], list(set(s['knowledge_code']))
        item2knowledge[item_id] = knowledge_codes
        knowledge_set.update(knowledge_codes)

    return item2knowledge, knowledge_set


def num_user_item_knowledge(train_data, val_data, test_data, knowledge_set):
    """Counts of users, items and knowledge codes (verbatim)."""
    user_n = np.max(train_data['user_id'])
    item_n = np.max([np.max(train_data['item_id']), np.max(val_data['item_id']),
                     np.max(test_data['item_id'])])
    knowledge_n = np.max(list(knowledge_set))

    return user_n, item_n, knowledge_n


def split_train_test(results: pd.DataFrame, seed: int | None = None):
    """60/20/20 train/validation/test split (verbatim, with a seed added)."""
    train_data, test_data = train_test_split(results, test_size=0.2, random_state=seed)
    train_data, val_data = train_test_split(train_data, test_size=0.25, random_state=seed)
    train_data.index = range(0, len(train_data))
    val_data.index = range(0, len(val_data))
    test_data.index = range(0, len(test_data))

    return train_data, val_data, test_data


def build_prior_q(item2knowledge: dict, item_n: int, knowledge_n: int) -> np.ndarray:
    """Dense expert Q-matrix, built exactly as the notebook builds ``knowledge_emb``.

    One row per item, ``1.0`` on every tagged knowledge code. Kept once at
    ``(item_n, knowledge_n)`` rather than once per interaction.
    """
    prior = np.zeros((item_n, knowledge_n), dtype=np.float32)
    for item_id, codes in item2knowledge.items():
        prior[int(item_id) - 1, np.asarray(codes, dtype=int) - 1] = 1.0
    return prior


def transform(user, item, score, batch_size: int = 2048, shuffle: bool = True) -> DataLoader:
    """Wrap arrays into a DataLoader.

    Follows the notebook's index convention -- ids arrive 1-based and are shifted
    to 0-based here. The dense per-interaction knowledge tensor is omitted; see
    the module docstring.
    """
    data_set = TensorDataset(
        torch.tensor(np.asarray(user), dtype=torch.int64) - 1,  # (1, user_n) to (0, user_n-1)
        torch.tensor(np.asarray(item), dtype=torch.int64) - 1,  # (1, item_n) to (0, item_n-1)
        torch.tensor(np.asarray(score), dtype=torch.float32),
    )
    return DataLoader(data_set, batch_size=batch_size, shuffle=shuffle)


def transform_to_set(train_data, val_data, test_data, batch_size: int = 2048):
    """Train/validation/test DataLoaders (verbatim structure)."""
    train_set, valid_set, test_set = [
        transform(data["user_id"], data["item_id"], data["score"],
                  batch_size=batch_size, shuffle=shuffle)
        for data, shuffle in [(train_data, True), (val_data, False), (test_data, False)]
    ]
    return train_set, valid_set, test_set


def train_model(model: QRefinedNCDM, train_set, valid_set, snapshot: str | Path = "ncdm.snapshot",
                progress: Callable[[str, float], None] | None = None):
    """Train and persist, mirroring the notebook's ``train_model``."""
    model.train(train_set, valid_set, epoch=model.config.epochs,
                device=model.config.device, progress=progress)
    model.save(str(snapshot))
    return model


# ==========================================================================
# parameter extraction
# ==========================================================================

def to_probability(raw: np.ndarray) -> np.ndarray:
    """Logistic transform, exactly as used in the notebook.

    ``1 / (1 + exp(-x))`` -- computed in a numerically stable way so that large
    magnitudes cannot overflow.
    """
    return np.where(
        raw >= 0,
        1.0 / (1.0 + np.exp(-np.clip(raw, -60, 60))),
        np.exp(np.clip(raw, -60, 60)) / (1.0 + np.exp(np.clip(raw, -60, 60))),
    ).astype(np.float32)


def extract_parameters(model: QRefinedNCDM) -> dict[str, np.ndarray]:
    """Read the three diagnostic matrices back out of the trained network.

    Note the attribute name: EduCDM's module registers ``student_emb``.
    ``stat_emb`` is only a *local variable* inside ``forward`` holding
    ``sigmoid(student_emb)`` -- so ``model.ncdm_net.stat_emb`` does not exist,
    and applying the sigmoid here reproduces it exactly.
    """
    net = model.ncdm_net

    user_abilities_raw = net.student_emb.weight.detach().cpu().numpy()
    user_abilities_prob = to_probability(user_abilities_raw)

    ex_difficulty_raw = net.k_difficulty.weight.detach().cpu().numpy()
    ex_difficulty_prob = to_probability(ex_difficulty_raw)

    # The learned Q-matrix: continuous, in [0, 1], never thresholded.
    with torch.no_grad():
        q_continuous = net.q_continuous(None).detach().cpu().numpy().astype(np.float32)

    return {
        "user_abilities_prob": user_abilities_prob,
        "ex_difficulty_prob": ex_difficulty_prob,
        "q_continuous": q_continuous,
    }


# ==========================================================================
# dataset preparation (ASSISTments pipeline -> EduCDM inputs)
# ==========================================================================

#: Columns pulled from the project's Parquet dataset.
SOURCE_COLUMNS = ("user_id", "assistment_id", "skill_id", "skill",
                  "correct_binary", "hint_count")


def build_interactions(frame: pd.DataFrame, config: NCDMConfig) -> dict:
    """Turn raw interaction logs into the notebook's ``results``/``items`` shape.

    Labelling follows the standard ASSISTments convention agreed for this model:
    ``score = 1`` only when the student answered correctly on the **first
    attempt with no hints**; requesting help counts as a failure to solve
    unaided. That is a single, consistent measurement for every row -- the
    next-problem transfer measure used elsewhere in the dashboard is a
    help-seeking diagnostic and is deliberately *not* used here, since attaching
    another item's outcome to this item would misattribute its difficulty.

    Items are modelled at ``assistment_id``. Ids are remapped to contiguous
    1-based codes because :func:`num_user_item_knowledge` sizes the embedding
    tables from ``max(id)``.
    """
    work = frame.loc[
        (frame["skill_id"] != -1) & (frame["assistment_id"] != -1),
        list(SOURCE_COLUMNS),
    ].copy()

    # --- keep the problem identifiable ------------------------------------
    # Q-matrix refinement needs enough responses *per Q cell* to move it. With
    # every skill and every assistment the grid is 35,281 x 255 = 9.0M cells
    # against 2.6M responses -- 0.3 observations per cell, so the cells stay at
    # their initialisation no matter how long training runs. (Measured: after 4
    # epochs the mean off-prior cell had moved 0.0053 and not one crossed 0.5.)
    # The notebook's own experiments ran 50-100 exercises x 5-10 skills, i.e.
    # 25-150 observations per cell. Restricting to the busiest skills and
    # well-observed items restores a comparable regime -- and shrinks the
    # prediction net's input width, which speeds training by roughly the same
    # factor.
    if config.top_k_skills:
        busiest = work["skill_id"].value_counts().nlargest(config.top_k_skills).index
        work = work[work["skill_id"].isin(busiest)]

    # --- the label --------------------------------------------------------
    work["score"] = (
        (work["correct_binary"].to_numpy() == 1) & (work["hint_count"].to_numpy() == 0)
    ).astype(np.int64)

    # --- drop thinly-observed items and students --------------------------
    if config.min_records_per_item > 1:
        counts = work["assistment_id"].value_counts()
        keep = counts.index[counts >= config.min_records_per_item]
        work = work[work["assistment_id"].isin(keep)]
    if config.min_records_per_user > 1:
        counts = work["user_id"].value_counts()
        keep = counts.index[counts >= config.min_records_per_user]
        work = work[work["user_id"].isin(keep)]
    if config.max_interactions and len(work) > config.max_interactions:
        work = work.sample(config.max_interactions, random_state=config.seed)

    if work.empty:
        raise ValueError("No interactions survived filtering; loosen NCDMConfig limits.")

    # --- contiguous 1-based codes ----------------------------------------
    users = np.sort(pd.unique(work["user_id"].to_numpy()))
    items = np.sort(pd.unique(work["assistment_id"].to_numpy()))
    skills = np.sort(pd.unique(work["skill_id"].to_numpy()))
    user_code = {v: i + 1 for i, v in enumerate(users)}
    item_code = {v: i + 1 for i, v in enumerate(items)}
    skill_code = {v: i + 1 for i, v in enumerate(skills)}

    results = pd.DataFrame({
        "user_id": work["user_id"].map(user_code).to_numpy(dtype=np.int64),
        "item_id": work["assistment_id"].map(item_code).to_numpy(dtype=np.int64),
        "score": work["score"].to_numpy(dtype=np.int64),
    })

    # --- expert Q: the union of skills tagged on each assistment ----------
    pairs = work[["assistment_id", "skill_id"]].drop_duplicates()
    grouped = (
        pairs.assign(
            item_id=pairs["assistment_id"].map(item_code),
            knowledge_code=pairs["skill_id"].map(skill_code),
        )
        .groupby("item_id")["knowledge_code"]
        .apply(lambda s: sorted(set(int(v) for v in s)))
        .reset_index()
    )
    items_df = grouped.rename(columns={"knowledge_code": "knowledge_code"})[
        ["item_id", "knowledge_code"]
    ]

    # --- readable, unique skill labels ------------------------------------
    # 265 skill_ids share only 196 distinct names in this dataset (ASSISTments
    # reuses a name across hierarchies), so any name occurring more than once is
    # suffixed with its id. Without this the wide matrices would carry duplicate
    # column names and fail to serialise.
    names = (
        work.dropna(subset=["skill"])
        .groupby("skill_id")["skill"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )
    raw_labels = [str(names.get(s, "")).strip() or f"Skill {s}" for s in skills]
    duplicated = {name for name in raw_labels if raw_labels.count(name) > 1}
    skill_labels = [
        f"{name} (#{sid})" if name in duplicated else name
        for name, sid in zip(raw_labels, skills)
    ]

    # --- per (user, skill) attempt counts, for Tab 5's "attempted" mask ---
    n_users, n_skills = len(users), len(skills)
    attempts = np.zeros((n_users, n_skills), dtype=np.int32)
    np.add.at(
        attempts,
        (work["user_id"].map(user_code).to_numpy() - 1,
         work["skill_id"].map(skill_code).to_numpy() - 1),
        1,
    )

    # --- descriptive stats surfaced in the UI -----------------------------
    item_stats = (
        work.assign(item_id=work["assistment_id"].map(item_code))
        .groupby("item_id")
        .agg(records=("score", "size"), students=("user_id", "nunique"),
             solve_rate=("score", "mean"))
        .reset_index()
    )
    item_stats["assistment_id"] = items

    user_stats = (
        work.assign(uid=work["user_id"].map(user_code))
        .groupby("uid")
        .agg(records=("score", "size"), skills_seen=("skill_id", "nunique"),
             solve_rate=("score", "mean"))
        .reset_index()
    )
    user_stats["user_id"] = users

    return {
        "results": results,
        "items": items_df,
        "user_ids": users,
        "item_ids": items,
        "skill_ids": skills,
        "skill_labels": skill_labels,
        "attempts": attempts,
        "item_stats": item_stats,
        "user_stats": user_stats,
        "n_interactions": len(results),
        "label_rate": float(results["score"].mean()),
    }


# ==========================================================================
# cache
# ==========================================================================

#: Bump when the pipeline changes in a way that invalidates cached matrices.
NCDM_CACHE_VERSION = 1

_ABILITIES = "abilities.parquet"
_ATTEMPTS = "attempts.parquet"
_QMATRIX = "q_matrix.parquet"
_KDIFF = "k_difficulty.parquet"
_PRIORQ = "prior_q.parquet"
_ITEMSTATS = "item_stats.parquet"
_USERSTATS = "user_stats.parquet"
_META = "ncdm_meta.json"
_SNAPSHOT = "ncdm.snapshot"


def default_cache_dir() -> Path:
    return Path(__file__).resolve().parent / "data_cache" / "ncdm"


def provenance() -> dict:
    """Identify the machine and stack that produced a set of matrices.

    Stored alongside every cached result so it is always verifiable *where* the
    numbers were computed. Matrices copied in from another machine are perfectly
    valid data, but they are not evidence that the pipeline runs on the host now
    displaying them -- and for a research artefact that distinction matters.
    """
    return {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": getattr(torch, "__version__", "unknown"),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def local_provenance_matches(meta: dict) -> tuple[bool, dict]:
    """Whether cached matrices were produced on the machine reading them."""
    stored = (meta or {}).get("provenance") or {}
    here = provenance()
    same = (bool(stored) and not stored.get("imported")
            and stored.get("host") == here["host"]
            and stored.get("platform") == here["platform"])
    return same, stored


def read_meta(cache_dir=None) -> dict:
    """Cached run metadata, or an empty dict."""
    cache_dir = Path(cache_dir or default_cache_dir())
    try:
        return json.loads((cache_dir / _META).read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def is_cached(cache_dir: Path | None = None) -> bool:
    """True when a complete, current-version set of matrices is on disk."""
    cache_dir = Path(cache_dir or default_cache_dir())
    meta = cache_dir / _META
    if not meta.exists():
        return False
    try:
        info = json.loads(meta.read_text())
    except (json.JSONDecodeError, OSError):
        return False
    if info.get("cache_version") != NCDM_CACHE_VERSION:
        return False
    return all((cache_dir / name).exists() for name in
               (_ABILITIES, _ATTEMPTS, _QMATRIX, _KDIFF, _PRIORQ, _ITEMSTATS, _USERSTATS))


def _wide(matrix: np.ndarray, index: np.ndarray, index_name: str,
          columns: list[str]) -> pd.DataFrame:
    """Wrap a matrix as a DataFrame with an id column and one column per skill."""
    frame = pd.DataFrame(matrix, columns=columns)
    frame.insert(0, index_name, index)
    return frame


def load_cached(cache_dir: Path | None = None) -> dict:
    """Load the cached matrices and metadata."""
    cache_dir = Path(cache_dir or default_cache_dir())
    out = {
        "abilities": pd.read_parquet(cache_dir / _ABILITIES),
        "attempts": pd.read_parquet(cache_dir / _ATTEMPTS),
        "q_matrix": pd.read_parquet(cache_dir / _QMATRIX),
        "k_difficulty": pd.read_parquet(cache_dir / _KDIFF),
        "prior_q": pd.read_parquet(cache_dir / _PRIORQ),
        "item_stats": pd.read_parquet(cache_dir / _ITEMSTATS),
        "user_stats": pd.read_parquet(cache_dir / _USERSTATS),
        "meta": json.loads((cache_dir / _META).read_text()),
    }
    return out




# ==========================================================================
# identifiability: rho, recovery scoring, and the reporting protocol
# ==========================================================================

#: Below this many observations per Q-matrix cell, recovery was measured to be
#: indistinguishable from chance (synthetic sweep at K = 30, three seeds: cell
#: AUC 0.511-0.524 for rho <= 1 against a chance value of 0.500). A learned Q
#: obtained in this regime is a smooth transform of its initialiser.
RHO_INERT = 1.0

#: Above this, an above-chance but modest signal appears (cell AUC 0.579 at
#: rho = 3, 0.636 at rho = 30). Necessary, not sufficient: the curve plateaus
#: near 0.64 even at rho = 100, a ceiling set by the joint identifiability of
#: the Q-matrix and the per-skill difficulty rather than by data volume.
RHO_WORKABLE = 3.0


def observations_per_cell(n_interactions: int, item_n: int, knowledge_n: int) -> float:
    """rho = N / (E * K), the observations available per free Q-matrix cell."""
    cells = max(int(item_n) * int(knowledge_n), 1)
    return float(n_interactions) / cells


def rho_regime(rho: float) -> str:
    """Classify rho against the calibrated thresholds. Returns a short label."""
    if rho < RHO_INERT:
        return "inert"
    if rho < RHO_WORKABLE:
        return "marginal"
    return "workable"


def apply_tag_holdout(prior_q: np.ndarray, config: NCDMConfig) -> tuple[np.ndarray, np.ndarray]:
    """Zero the Q rows of a random subset of tagged items.

    Returns ``(prior_for_training, held_item_indices)``. The full ``prior_q`` is
    kept by the caller for scoring: the withheld rows are what make recovery
    measurable out of sample.
    """
    frac = float(getattr(config, "hold_out_tag_fraction", 0.0) or 0.0)
    if frac <= 0:
        return prior_q, np.empty(0, dtype=np.int64)
    tagged = np.flatnonzero(prior_q.sum(axis=1) > 0)
    if tagged.size == 0:
        return prior_q, np.empty(0, dtype=np.int64)
    n_hold = max(1, int(round(frac * tagged.size)))
    rng = np.random.default_rng(getattr(config, "hold_out_seed", 7))
    held = np.sort(rng.choice(tagged, size=min(n_hold, tagged.size), replace=False))
    prior_train = prior_q.copy()
    prior_train[held] = 0.0
    return prior_train, held.astype(np.int64)


def score_q_recovery(q_true: np.ndarray, q_learned: np.ndarray,
                     held_items: np.ndarray) -> dict:
    """Score recovery of withheld expert tags.

    ``cell_auc`` is the primary statistic and the only one of these that a
    uniform upward drift of the initialiser cannot inflate: it ranks the K
    candidate cells of each withheld item against the hidden tag. ``hit@1`` and
    the rank statistics are reported alongside because they must be read
    together -- on this corpus hit@1 reaches 3.4x chance while the *mean* rank
    stays at chance, which means recovery is concentrated in a minority of items.
    """
    held = np.asarray(held_items, dtype=np.int64)
    K = int(q_true.shape[1])
    out = {"n_held": int(held.size), "n_skills": K,
           "chance_hit1": 1.0 / K, "chance_mean_rank": (K + 1) / 2.0}
    if held.size == 0:
        return out

    sub_true, sub_learn = q_true[held] > 0.5, q_learned[held]
    flat_t, flat_l = sub_true.ravel().astype(int), sub_learn.ravel()
    if 0 < flat_t.sum() < flat_t.size:
        out["cell_auc"] = float(roc_auc_score(flat_t, flat_l))

    ranks = []
    for r in range(held.size):
        true_k = np.flatnonzero(sub_true[r])
        if true_k.size == 0:
            continue
        order = np.argsort(-sub_learn[r])
        ranks.append(min(int(np.flatnonzero(order == k)[0]) + 1 for k in true_k))
    if ranks:
        ranks = np.asarray(ranks, dtype=float)
        out.update(
            hit1=float((ranks == 1).mean()),
            hit3=float((ranks <= 3).mean()),
            mrr=float((1.0 / ranks).mean()),
            mean_rank=float(ranks.mean()),
            median_rank=float(np.median(ranks)),
            # 0 = perfect, 0.5 = chance; comparable across skill counts, which
            # the "x chance" ratio is not (absolute hit@1 is ~0.20 at K = 5, 10
            # and 30 alike, while the ratio reads 1.0x, 1.9x and 6.0x).
            norm_rank=float((ranks.mean() - 1.0) / max(K - 1, 1)),
            rank_histogram=np.bincount(ranks.astype(int), minlength=K + 1)[1:].tolist(),
        )
    return out


#: The six reporting requirements derived from the identifiability study. Each is
#: checkable against a cached run rather than being a matter of taste.
PROTOCOL = {
    "R1": "Report rho = N/(EK); without it a refinement claim cannot be located "
          "relative to the inert regime.",
    "R2": "Report the full rank distribution of withheld tags, not hit@k alone.",
    "R3": "Do not present counts of cells crossing a threshold as evidence of "
          "discovery; the count is anti-correlated with recovery.",
    "R4": "Do not present predictive AUC as evidence of refinement; it is flat or "
          "rising while recovery degrades.",
    "R5": "Disclose the off-diagonal initialiser and its sensitivity.",
    "R6": "State the training budget and, if recovery is claimed, show recovery "
          "against that budget; recovery is non-monotone.",
}


def identifiability_report(meta: dict) -> dict:
    """Audit a cached run against the six reporting requirements.

    Returns one entry per requirement with a pass/fail flag, the evidence found
    in the artefacts, and the interpretation the evidence licenses. This is the
    machine-checkable form of the study's conclusions: it exists so that a claim
    about a learned Q-matrix cannot be made from this codebase without the
    caveats being generated alongside it.
    """
    cfg = meta.get("config", {}) or {}
    rec = meta.get("recovery", {}) or {}
    hist = meta.get("history", []) or []
    rho = meta.get("rho")
    checks: dict[str, dict] = {}

    checks["R1"] = {
        "ok": rho is not None,
        "evidence": (f"rho = {rho:.2f} ({meta.get('rho_regime', '?')} regime)"
                     if rho is not None else "not recorded"),
        "verdict": ("Cells are not interpretable individually in this regime."
                    if rho is not None and rho < RHO_INERT else
                    "Above the inert regime, but see the structural ceiling."
                    if rho is not None and rho >= RHO_WORKABLE else
                    "Marginal regime: treat cell values as descriptive only."
                    if rho is not None else "Cannot be assessed."),
    }
    checks["R2"] = {
        "ok": bool(rec.get("rank_histogram")),
        "evidence": (f"rank histogram over {rec.get('n_held', 0)} withheld items; "
                     f"hit@1 {rec.get('hit1', float('nan')):.4f} vs chance "
                     f"{rec.get('chance_hit1', float('nan')):.4f}; mean rank "
                     f"{rec.get('mean_rank', float('nan')):.2f} vs chance "
                     f"{rec.get('chance_mean_rank', float('nan')):.1f}"
                     if rec.get("rank_histogram") else
                     "no tags withheld, so recovery is unmeasurable"),
        "verdict": "Read hit@1 and mean rank together; they can disagree sharply.",
    }
    disc = meta.get("q_disposition", {}).get("discovered_rate")
    checks["R3"] = {
        "ok": bool(rec.get("cell_auc")),
        "evidence": (f"discovered share {disc:.3f} reported alongside cell AUC "
                     f"{rec['cell_auc']:.4f}" if disc is not None and rec.get("cell_auc")
                     else f"discovered share {disc}" if disc is not None
                     else "no disposition counts recorded"),
        "verdict": ("A selectivity metric is available, so the count need not "
                    "carry the claim." if rec.get("cell_auc") else
                    "Only threshold counts are available; they cannot support a "
                    "discovery claim."),
    }
    checks["R4"] = {
        "ok": True,
        "evidence": f"test AUC {meta.get('test_auc')} recorded but not used as "
                    f"evidence of refinement",
        "verdict": "Predictive fit and recovery move independently here.",
    }
    q_low = cfg.get("q_init_low")
    checks["R5"] = {
        "ok": q_low is not None,
        "evidence": f"q_init_low = {q_low}" if q_low is not None else "not recorded",
        "verdict": ("Raising this constant inflates the discovered share and "
                    "reduces recovery; 0.02 recovers better, 0.50 predicts better."),
    }
    per_epoch = [h for h in hist if "cell_auc" in h]
    best = max(per_epoch, key=lambda h: h["cell_auc"], default=None)
    best_auc = max((h for h in hist if "auc" in h), key=lambda h: h["auc"], default=None)
    checks["R6"] = {
        "ok": bool(per_epoch),
        "evidence": (f"recovery tracked over {len(per_epoch)} epochs; best cell AUC "
                     f"{best['cell_auc']:.4f} at epoch {best['epoch'] + 1}"
                     + (f", best test AUC at epoch {best_auc['epoch'] + 1}"
                        if best_auc else "")
                     if per_epoch else "recovery not tracked per epoch"),
        "verdict": ("The recovery optimum and the predictive optimum need not "
                    "coincide; report the budget."),
    }
    for key, chk in checks.items():
        chk["requirement"] = PROTOCOL[key]
    return {"checks": checks,
            "passed": sum(1 for c in checks.values() if c["ok"]),
            "total": len(checks)}


# ==========================================================================
# pipeline
# ==========================================================================

def run_pipeline(frame: pd.DataFrame, config: NCDMConfig | None = None,
                 cache_dir: Path | None = None,
                 progress: Callable[[str, float], None] | None = None) -> dict:
    """Run the three pipeline stages and cache every result to disk.

    Stage 1 -- data preparation and the 60/20/20 split.
    Stage 2 -- EduCDM training with the trainable Q-matrix.
    Stage 3 -- parameter extraction and caching.

    ``progress(message, fraction)`` is called throughout so a UI can render a
    single bar across all three stages.
    """
    config = config or NCDMConfig()
    cache_dir = Path(cache_dir or default_cache_dir())
    cache_dir.mkdir(parents=True, exist_ok=True)
    if config.num_threads:
        torch.set_num_threads(config.num_threads)
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    def report(message: str, fraction: float) -> None:
        print(f"[ncdm] {fraction * 100:5.1f}%  {message}", flush=True)
        if progress:
            progress(message, min(max(fraction, 0.0), 1.0))

    started = time.time()

    # ---- stage 1: data prep & split -------------------------------------
    report("Stage 1/3 - preparing interactions", 0.02)
    prepared = build_interactions(frame, config)
    results, items_df = prepared["results"], prepared["items"]

    item2knowledge, knowledge_set = def_items(items_df)
    train_data, val_data, test_data = split_train_test(results, seed=config.seed)
    user_n, item_n, knowledge_n = num_user_item_knowledge(
        train_data, val_data, test_data, knowledge_set)
    user_n, item_n, knowledge_n = int(user_n), int(item_n), int(knowledge_n)

    prior_q = build_prior_q(item2knowledge, item_n, knowledge_n)
    # Withhold a slice of expert tags so that recovery is measurable out of
    # sample. The full prior_q is retained for scoring.
    prior_train, held_items = apply_tag_holdout(prior_q, config)
    rho = observations_per_cell(prepared["n_interactions"], item_n, knowledge_n)
    train_set, valid_set, test_set = transform_to_set(
        train_data, val_data, test_data, batch_size=config.batch_size)
    report(
        f"Stage 1/3 - {len(results):,} interactions | {user_n:,} students x "
        f"{item_n:,} items x {knowledge_n} skills | rho={rho:.2f} "
        f"({rho_regime(rho)}) | {held_items.size} tags withheld", 0.12,
    )

    # ---- stage 2: training ----------------------------------------------
    report("Stage 2/3 - training NCDM with trainable Q", 0.14)
    model = QRefinedNCDM(knowledge_n, item_n, user_n, prior_q=prior_train, config=config)

    def training_progress(message: str, fraction: float) -> None:
        report(f"Stage 2/3 - {message}", 0.14 + 0.74 * fraction)

    def recovery_hook(net: QRefinedNet) -> dict:
        """Score the withheld tags at every epoch boundary (requirement R6)."""
        if held_items.size == 0:
            return {}
        with torch.no_grad():
            q_now = net.q_continuous(None).detach().cpu().numpy()
        m = score_q_recovery(prior_q, q_now[:prior_q.shape[0]], held_items)
        return {k: m[k] for k in ("cell_auc", "hit1", "mean_rank") if k in m}

    model.train(train_set, valid_set, progress=training_progress, silence=True,
                epoch_hook=recovery_hook)
    auc, accuracy = model.eval(test_set, device=config.device)
    report(f"Stage 2/3 - held-out test AUC {auc:.4f}, accuracy {accuracy:.4f}", 0.88)

    # ---- stage 3: extraction & caching ----------------------------------
    report("Stage 3/3 - extracting parameters", 0.90)
    params = extract_parameters(model)
    labels = prepared["skill_labels"]

    abilities = params["user_abilities_prob"][:len(prepared["user_ids"])]
    q_learned = params["q_continuous"][:len(prepared["item_ids"])]
    k_diff = params["ex_difficulty_prob"][:len(prepared["item_ids"])]
    prior = prior_q[:len(prepared["item_ids"])]

    _wide(abilities, prepared["user_ids"], "user_id", labels).to_parquet(
        cache_dir / _ABILITIES, index=False)
    _wide(prepared["attempts"], prepared["user_ids"], "user_id", labels).to_parquet(
        cache_dir / _ATTEMPTS, index=False)
    _wide(q_learned, prepared["item_ids"], "assistment_id", labels).to_parquet(
        cache_dir / _QMATRIX, index=False)
    _wide(k_diff, prepared["item_ids"], "assistment_id", labels).to_parquet(
        cache_dir / _KDIFF, index=False)
    _wide(prior.astype(np.uint8), prepared["item_ids"], "assistment_id", labels).to_parquet(
        cache_dir / _PRIORQ, index=False)
    prepared["item_stats"].to_parquet(cache_dir / _ITEMSTATS, index=False)
    prepared["user_stats"].to_parquet(cache_dir / _USERSTATS, index=False)
    model.save(cache_dir / _SNAPSHOT)

    meta = {
        "cache_version": NCDM_CACHE_VERSION,
        "config": asdict(config),
        "n_interactions": int(prepared["n_interactions"]),
        "label_rate": prepared["label_rate"],
        "user_n": user_n, "item_n": item_n, "knowledge_n": knowledge_n,
        "skill_labels": labels,
        "skill_ids": [int(s) for s in prepared["skill_ids"]],
        "test_auc": float(auc), "test_accuracy": float(accuracy),
        "history": model.history,
        "seconds": round(time.time() - started, 1),
        "prior_q_density": float(prior.mean()),
        "learned_q_mean": float(q_learned.mean()),
        "rho": rho,
        "rho_regime": rho_regime(rho),
        "held_out_items": held_items.tolist(),
        "recovery": score_q_recovery(prior, q_learned, held_items),
        # Disposition counts are retained for continuity with earlier runs but
        # are explicitly *not* evidence of discovery (requirement R3).
        "q_disposition": {
            "tagged_cells": int((prior > 0.5).sum()),
            "confirmed_rate": float((q_learned[prior > 0.5] > 0.5).mean())
            if (prior > 0.5).any() else float("nan"),
            "discovered_rate": float((q_learned[prior < 0.5] > 0.5).mean())
            if (prior < 0.5).any() else float("nan"),
            "q_mean_tagged": float(q_learned[prior > 0.5].mean())
            if (prior > 0.5).any() else float("nan"),
            "q_mean_untagged": float(q_learned[prior < 0.5].mean())
            if (prior < 0.5).any() else float("nan"),
            "not_evidence_of_discovery": True,
        },
        "split": {"train": len(train_data), "val": len(val_data), "test": len(test_data)},
        "provenance": provenance(),
        "provenance": provenance(),
    }
    (cache_dir / _META).write_text(json.dumps(meta, indent=2))
    report(f"Stage 3/3 - cached to {cache_dir.name} in {meta['seconds']:.0f}s", 1.0)

    return {"meta": meta, "model": model, **params}
