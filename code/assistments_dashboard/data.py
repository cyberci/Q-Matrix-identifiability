"""
Data access layer: loading, filtering and aggregation.

Performance model
-----------------
Three deliberate choices keep the app responsive on a ~10M-row table:

1. **Column bundles, loaded lazily.** Nothing ever loads the whole table. Each
   view declares the columns it needs and those are read with Parquet projection
   pushdown. Because the app uses a segmented view selector rather than
   ``st.tabs`` (Streamlit eagerly executes the body of *every* tab), only the
   columns for the view actually on screen are ever touched.
2. **``cache_resource`` for big frames, ``cache_data`` for small results.**
   ``st.cache_data`` deep-copies its return value on every call, which would be
   ruinous for a 500 MB frame. Loaded columns are therefore cached with
   ``st.cache_resource`` and treated as strictly read-only; the small aggregates
   computed from them use ``st.cache_data``.
3. **Filters as a boolean mask, not a copy.** Filtering produces a reusable
   ``numpy`` mask aligned to dataset row order. When no filter is active the mask
   is ``None``, which short-circuits every downstream operation to a no-copy path.
"""

from __future__ import annotations

from typing import Callable, Iterable, NamedTuple, Sequence

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as pads
import streamlit as st

from . import config as C
from . import ingest

# --------------------------------------------------------------------------
# column bundles
# --------------------------------------------------------------------------

#: Columns needed to evaluate the sidebar filters.
FILTER_COLUMNS = (
    "user_id", "school_id", "teacher_id", "skill",
    "start_time", "tutor_mode", "original",
)

#: Overview tab: distinct counts and activity over time.
KPI_COLUMNS = (
    "user_id", "problem_id", "school_id", "teacher_id", "skill",
    "student_class_id", "correct_binary", "solved_eventually", "hint_count",
    "start_time", "dominant_affect", "problem_type", "type",
)

#: Affective Research tab: the four detectors plus performance metrics.
AFFECT_COLUMNS = tuple(C.AFFECT_COLS) + (
    "correct", "correct_binary", "solved_eventually", "hint_count", "attempt_count",
    "ms_first_response", "overlap_time", "bottom_hint", "skill",
    "dominant_affect", "prev_dominant_affect",
)

#: Autonomous Insights tab: mined behavioural features.
INSIGHT_COLUMNS = tuple(C.AFFECT_COLS) + (
    "off_task_s", "abandoned_gap_s", "max_action_gap_s", "action_span_s",
    "n_fast_answers", "n_rapid_hints", "n_actions", "n_hint_actions",
    "n_answer_actions", "seq_index", "gap_prev_s", "prior_correct_rate",
    "correct_binary", "solved_eventually", "hint_count", "attempt_count",
    "ms_first_response", "bottom_hint", "user_id", "skill", "dominant_affect",
)

#: Narrow numeric types applied after load to squeeze the in-memory footprint.
_LOAD_DOWNCAST = {
    "n_correct_answers": "int16", "n_wrong_answers": "int16",
    "n_actions": "int16", "n_hint_actions": "int16", "n_answer_actions": "int16",
    "n_fast_answers": "int16", "n_rapid_hints": "int16", "n_scaffold_actions": "int16",
    "n_resume_actions": "int16",
}

#: Columns stored as strings but far more compact (and faster to group) as
#: pandas categoricals.
_CATEGORICAL = ("skill", "problem_type", "tutor_mode", "type", "first_action")


# --------------------------------------------------------------------------
# filter state
# --------------------------------------------------------------------------

def _n_distinct(values: np.ndarray) -> int:
    """Distinct count that ignores the missing-identifier sentinel."""
    unique = pd.unique(values)
    return int((unique != C.MISSING_ID).sum())


class Filters(NamedTuple):
    """Immutable, hashable snapshot of the sidebar selections.

    Being hashable is what lets it serve as a Streamlit cache key.
    """

    schools: tuple = ()
    teachers: tuple = ()
    skills: tuple = ()
    students: tuple = ()
    tutor_modes: tuple = ()
    date_from: str | None = None
    date_to: str | None = None
    main_problems_only: bool = False
    include_untagged_skill: bool = True

    @property
    def is_empty(self) -> bool:
        """True when the filter set selects the entire dataset."""
        return not (
            self.schools or self.teachers or self.skills or self.students
            or self.tutor_modes or self.date_from or self.date_to
            or self.main_problems_only or not self.include_untagged_skill
        )

    def describe(self) -> str:
        """Short human-readable summary for captions and export filenames."""
        parts = []
        for label, values in (
            ("school", self.schools), ("teacher", self.teachers),
            ("skill", self.skills), ("student", self.students),
            ("mode", self.tutor_modes),
        ):
            if values:
                parts.append(f"{len(values)} {label}{'s' if len(values) > 1 else ''}")
        if self.date_from or self.date_to:
            parts.append(f"{self.date_from or 'start'} to {self.date_to or 'end'}")
        if self.main_problems_only:
            parts.append("main problems only")
        if not self.include_untagged_skill:
            parts.append("skill-tagged only")
        return ", ".join(parts) if parts else "entire dataset"


# --------------------------------------------------------------------------
# dataset handle and loading
# --------------------------------------------------------------------------

def ensure_dataset(progress: Callable[[str, float], None] | None = None) -> dict:
    """Build the Parquet cache on first launch; return the manifest."""
    if not ingest.is_cache_valid():
        ingest.build_parquet(progress=progress)
    return ingest.read_manifest()


@st.cache_resource(show_spinner=False)
def _dataset() -> pads.Dataset:
    """Handle on the Parquet dataset.

    Parts are listed in sorted order so that row order -- and therefore the
    alignment between every loaded column and the filter mask -- is stable.
    """
    files = sorted(str(p) for p in C.PARQUET_DIR.glob("*.parquet"))
    return pads.dataset(files, format="parquet")


def available_columns() -> list[str]:
    """Every column in the published dataset."""
    return list(_dataset().schema.names)


# ``max_entries`` bounds total memory: at most this many column bundles are held
# at once, and Streamlit evicts the least recently used beyond that.
@st.cache_resource(show_spinner="Loading columns...", max_entries=4)
def load_columns(columns: tuple[str, ...]) -> pd.DataFrame:
    """Read ``columns`` for the whole dataset, in stable row order.

    The result is cached and **must be treated as read-only** -- callers receive
    the shared object, not a copy.
    """
    table = _dataset().to_table(columns=list(columns))
    frame = table.to_pandas(split_blocks=True, self_destruct=True)
    del table
    for name in _CATEGORICAL:
        if name in frame.columns and not isinstance(frame[name].dtype, pd.CategoricalDtype):
            frame[name] = frame[name].astype("category")
    for name, dtype in _LOAD_DOWNCAST.items():
        if name in frame.columns:
            frame[name] = frame[name].clip(np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)
    return frame


@st.cache_resource(show_spinner=False, max_entries=3)
def load_single_column(name: str) -> pd.Series:
    """Read one column (used for ad-hoc sorting in the Data Explorer)."""
    return load_columns((name,))[name]


# --------------------------------------------------------------------------
# filtering
# --------------------------------------------------------------------------

@st.cache_data(show_spinner=False, max_entries=6)
def _filter_mask(filters: Filters) -> np.ndarray | None:
    """Boolean mask over dataset rows, or ``None`` meaning "keep everything"."""
    if filters.is_empty:
        return None

    frame = load_columns(FILTER_COLUMNS)
    mask = np.ones(len(frame), dtype=bool)

    if filters.schools:
        mask &= np.isin(frame["school_id"].to_numpy(), np.array(filters.schools, dtype="int32"))
    if filters.teachers:
        mask &= np.isin(frame["teacher_id"].to_numpy(), np.array(filters.teachers, dtype="int32"))
    if filters.students:
        mask &= np.isin(frame["user_id"].to_numpy(), np.array(filters.students, dtype="int32"))
    if filters.skills:
        # Comparing category codes avoids materialising 10M Python strings.
        skill = frame["skill"]
        wanted = [s for s in filters.skills if s in skill.cat.categories]
        codes = skill.cat.codes.to_numpy()
        keep = np.isin(codes, [skill.cat.categories.get_loc(s) for s in wanted]) if wanted \
            else np.zeros(len(frame), dtype=bool)
        mask &= keep
    elif not filters.include_untagged_skill:
        mask &= frame["skill"].cat.codes.to_numpy() >= 0
    if filters.tutor_modes:
        mode = frame["tutor_mode"]
        wanted = [m for m in filters.tutor_modes if m in mode.cat.categories]
        mask &= np.isin(mode.cat.codes.to_numpy(),
                        [mode.cat.categories.get_loc(m) for m in wanted]) if wanted \
            else np.zeros(len(frame), dtype=bool)
    if filters.main_problems_only:
        mask &= frame["original"].to_numpy() == 1
    if filters.date_from:
        mask &= frame["start_time"].to_numpy() >= np.datetime64(filters.date_from)
    if filters.date_to:
        # Inclusive of the whole end day.
        end = np.datetime64(filters.date_to) + np.timedelta64(1, "D")
        mask &= frame["start_time"].to_numpy() < end
    return mask


def filtered_row_count(filters: Filters) -> int:
    """Number of rows selected by ``filters``."""
    mask = _filter_mask(filters)
    return int(len(load_columns(FILTER_COLUMNS)) if mask is None else mask.sum())


def _select(columns: tuple[str, ...], filters: Filters) -> pd.DataFrame:
    """Load ``columns`` and apply ``filters``.

    Returns the shared cached frame itself when no filter is active, avoiding a
    full-table copy in the common "no filters" case. The result must not be
    mutated in place.
    """
    frame = load_columns(columns)
    mask = _filter_mask(filters)
    return frame if mask is None else frame.loc[mask]


def _maybe_sample(frame: pd.DataFrame, limit: int | None = None) -> tuple[pd.DataFrame, bool]:
    """Down-sample for point-heavy charts. Returns ``(frame, was_sampled)``."""
    limit = limit or C.CHART_SAMPLE_THRESHOLD
    if len(frame) <= limit:
        return frame, False
    rng = np.random.default_rng(C.RANDOM_SEED)
    idx = rng.choice(len(frame), size=limit, replace=False)
    idx.sort()
    return frame.iloc[idx], True


# --------------------------------------------------------------------------
# filter option lists (cascading)
# --------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def filter_options(schools: tuple = (), teachers: tuple = ()) -> dict:
    """Options for the sidebar, narrowed by any upstream selection.

    Teachers are restricted to the chosen schools and students to the chosen
    schools/teachers, so the filter panel never offers a combination that
    yields zero rows.
    """
    frame = load_columns(FILTER_COLUMNS)
    # The sentinel is never offered as a choice: a filter for "school -1" would
    # look like a real school to the user.
    def _clean(values: np.ndarray) -> np.ndarray:
        unique = np.sort(pd.unique(values))
        return unique[unique != C.MISSING_ID]

    school_ids = _clean(frame["school_id"].to_numpy())

    scope = np.ones(len(frame), dtype=bool)
    if schools:
        scope &= np.isin(frame["school_id"].to_numpy(), np.array(schools, dtype="int32"))
    teacher_pool = frame["teacher_id"].to_numpy()[scope] if schools else frame["teacher_id"].to_numpy()
    teacher_ids = _clean(teacher_pool)

    if teachers:
        scope &= np.isin(frame["teacher_id"].to_numpy(), np.array(teachers, dtype="int32"))
    students = _clean(frame["user_id"].to_numpy()[scope])

    return {
        "schools": school_ids.tolist(),
        "teachers": teacher_ids.tolist(),
        "skills": sorted(str(s) for s in frame["skill"].cat.categories),
        "students": students.tolist(),
        "tutor_modes": sorted(str(m) for m in frame["tutor_mode"].cat.categories),
        "date_min": pd.Timestamp(frame["start_time"].min()).date().isoformat(),
        "date_max": pd.Timestamp(frame["start_time"].max()).date().isoformat(),
    }


# --------------------------------------------------------------------------
# Tab 1 -- overview aggregations
# --------------------------------------------------------------------------

@st.cache_data(show_spinner=False, max_entries=8)
def kpi_summary(filters: Filters) -> dict:
    """Distinct counts and headline rates for the filtered selection."""
    frame = _select(KPI_COLUMNS, filters)
    n = len(frame)
    if n == 0:
        return {"rows": 0}

    skill_codes = frame["skill"].cat.codes.to_numpy()
    return {
        "rows": n,
        "students": _n_distinct(frame["user_id"].to_numpy()),
        "problems": _n_distinct(frame["problem_id"].to_numpy()),
        "schools": _n_distinct(frame["school_id"].to_numpy()),
        "teachers": _n_distinct(frame["teacher_id"].to_numpy()),
        "classes": _n_distinct(frame["student_class_id"].to_numpy()),
        # Distinct *named* skills: -1 is the code for untagged rows.
        "skills": int(np.unique(skill_codes[skill_codes >= 0]).size),
        "untagged_share": float((skill_codes < 0).mean()),
        "correct_rate": float(frame["correct_binary"].mean()),
        "hint_rate": float((frame["hint_count"].to_numpy() > 0).mean()),
    }


@st.cache_data(show_spinner=False, max_entries=8)
def activity_over_time(filters: Filters, freq: str = "W") -> pd.DataFrame:
    """Problem volume, success rate and mean affect per time bucket."""
    frame = _select(KPI_COLUMNS, filters)
    if frame.empty:
        return pd.DataFrame()
    bucket = frame["start_time"].dt.to_period(freq).dt.start_time
    grouped = frame.groupby(bucket, observed=True).agg(
        problems=("correct_binary", "size"),
        correct_rate=("correct_binary", "mean"),
        students=("user_id", "nunique"),
    )
    return grouped.reset_index(names="period")


@st.cache_data(show_spinner=False, max_entries=8)
def dominant_state_mix(filters: Filters) -> pd.DataFrame:
    """Share of problems in which each affective state is the dominant one."""
    frame = _select(KPI_COLUMNS, filters)
    if frame.empty:
        return pd.DataFrame()
    counts = np.bincount(frame["dominant_affect"].to_numpy() + 1, minlength=5)
    total = counts.sum()
    rows = [
        {"state": C.AFFECT_LABELS[name], "key": name,
         "share": counts[code + 1] / total, "records": int(counts[code + 1])}
        for name, code in C.AFFECT_CODES.items()
    ]
    if counts[0]:
        rows.append({"state": "Undetermined", "key": "undetermined",
                     "share": counts[0] / total, "records": int(counts[0])})
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False, max_entries=8)
def dimension_breakdown(filters: Filters, dimension: str, top_n: int = 15) -> pd.DataFrame:
    """Record volume and success rate for the busiest values of ``dimension``."""
    columns = tuple(dict.fromkeys(KPI_COLUMNS + (dimension,)))
    frame = _select(columns, filters)
    if frame.empty:
        return pd.DataFrame()
    grouped = frame.groupby(dimension, observed=True).agg(
        records=("correct_binary", "size"),
        correct_rate=("correct_binary", "mean"),
        students=("user_id", "nunique"),
    )
    return grouped.nlargest(top_n, "records").reset_index()


# --------------------------------------------------------------------------
# Tab 2 -- affective research
# --------------------------------------------------------------------------

#: Metrics offered alongside the affect detectors in the correlation matrix.
CORRELATION_METRICS = (
    "correct", "solved_eventually", "hint_count", "attempt_count",
    "ms_first_response", "overlap_time", "bottom_hint",
)


@st.cache_data(show_spinner=False, max_entries=8)
def affect_correlation(
    filters: Filters,
    metrics: tuple[str, ...] = CORRELATION_METRICS,
    method: str = "pearson",
    log_times: bool = True,
) -> tuple[pd.DataFrame, int]:
    """Correlation matrix over the affect detectors and performance metrics.

    Response-time columns are heavily right-skewed, so they are log1p-transformed
    by default -- a linear correlation against raw milliseconds is dominated by a
    handful of multi-hour outliers and understates the real association.

    Returns ``(matrix, n_used)``.
    """
    columns = tuple(dict.fromkeys(C.AFFECT_COLS + list(metrics)))
    frame = _select(tuple(c for c in columns if c in AFFECT_COLUMNS), filters)
    if frame.empty:
        return pd.DataFrame(), 0

    # Spearman needs a rank transform per column, which is far more expensive;
    # cap the sample so the UI stays interactive on the full 10M rows.
    limit = C.CHART_SAMPLE_THRESHOLD * 4 if method == "pearson" else C.CHART_SAMPLE_THRESHOLD
    sampled, _ = _maybe_sample(frame, limit)

    numeric = sampled.select_dtypes(include=[np.number]).astype("float64")
    if log_times:
        for name in ("ms_first_response", "overlap_time"):
            if name in numeric.columns:
                numeric[name] = np.log1p(numeric[name].clip(lower=0))
    matrix = numeric.corr(method=method)

    order = [c for c in C.AFFECT_COLS if c in matrix.columns]
    order += [c for c in matrix.columns if c not in order]
    matrix = matrix.loc[order, order]
    labels = {**C.AFFECT_LABELS, **C.PERFORMANCE_LABELS}
    pretty = [labels.get(c, c) for c in matrix.columns]
    matrix.columns, matrix.index = pretty, pretty
    return matrix, len(sampled)


@st.cache_data(show_spinner=False, max_entries=8)
def skill_affect_profile(
    filters: Filters, min_records: int = 500, top_n: int = 20, rank_by: str = "frustration"
) -> pd.DataFrame:
    """Mean affect per skill, for skills with enough data to be meaningful."""
    frame = _select(AFFECT_COLUMNS, filters)
    if frame.empty:
        return pd.DataFrame()
    grouped = frame.groupby("skill", observed=True).agg(
        records=("correct_binary", "size"),
        correct_rate=("correct_binary", "mean"),
        mean_hints=("hint_count", "mean"),
        **{name: (name, "mean") for name in C.AFFECT_COLS},
    )
    grouped = grouped[grouped["records"] >= min_records]
    if grouped.empty:
        return pd.DataFrame()
    key = rank_by if rank_by in grouped.columns else "frustration"
    return grouped.nlargest(top_n, key).reset_index()


@st.cache_data(show_spinner=False, max_entries=8)
def affect_by_outcome(
    filters: Filters, outcome: str = "correct_binary", max_points: int = 60_000
) -> tuple[pd.DataFrame, bool]:
    """Long-form affect values grouped by a performance outcome.

    Shaped for violin/box plots: one row per (record, affective state).
    """
    frame = _select(AFFECT_COLUMNS, filters)
    if frame.empty:
        return pd.DataFrame(), False

    if outcome == "hint_bucket":
        hints = frame["hint_count"].to_numpy()
        group = pd.Categorical(
            np.select([hints == 0, hints <= 2, hints <= 4], ["0", "1-2", "3-4"], "5+"),
            categories=["0", "1-2", "3-4", "5+"], ordered=True,
        )
    elif outcome == "attempt_bucket":
        attempts = frame["attempt_count"].to_numpy()
        group = pd.Categorical(
            np.select([attempts <= 1, attempts <= 2, attempts <= 5], ["1", "2", "3-5"], "6+"),
            categories=["1", "2", "3-5", "6+"], ordered=True,
        )
    elif outcome == "bottom_hint":
        group = pd.Categorical(
            np.where(frame["bottom_hint"].to_numpy() == 1, "Saw answer", "Did not"),
            categories=["Did not", "Saw answer"], ordered=True,
        )
    else:
        group = pd.Categorical(
            np.where(frame["correct_binary"].to_numpy() == 1, "Correct", "Incorrect"),
            categories=["Incorrect", "Correct"], ordered=True,
        )

    working = frame[list(C.AFFECT_COLS)].copy()
    working["group"] = group
    sampled, was_sampled = _maybe_sample(working, max_points)
    long = sampled.melt(id_vars="group", var_name="state", value_name="confidence")
    long["state"] = long["state"].map(C.AFFECT_LABELS)
    return long.dropna(subset=["confidence"]), was_sampled


@st.cache_data(show_spinner=False, max_entries=8)
def affect_transitions(filters: Filters, normalize: str = "row") -> tuple[pd.DataFrame, int]:
    """Transition matrix between dominant affective states of consecutive problems.

    Only within-session pairs count: ``prev_dominant_affect`` was set to -1 during
    ingestion wherever more than :data:`config.SESSION_BREAK_S` elapsed between
    problems, so a student returning the next day does not register as a
    "transition".

    Returns ``(matrix, n_pairs)``.
    """
    frame = _select(AFFECT_COLUMNS, filters)
    if frame.empty:
        return pd.DataFrame(), 0

    prev = frame["prev_dominant_affect"].to_numpy()
    cur = frame["dominant_affect"].to_numpy()
    valid = (prev >= 0) & (cur >= 0)
    if not valid.any():
        return pd.DataFrame(), 0

    n_states = len(C.AFFECT_COLS)
    counts = np.bincount(
        prev[valid].astype(np.int64) * n_states + cur[valid].astype(np.int64),
        minlength=n_states * n_states,
    ).reshape(n_states, n_states).astype("float64")
    total = int(counts.sum())

    if normalize == "row":
        # P(next state | previous state)
        with np.errstate(invalid="ignore", divide="ignore"):
            values = counts / counts.sum(axis=1, keepdims=True)
        values = np.nan_to_num(values)
    elif normalize == "overall":
        values = counts / total
    else:
        values = counts

    labels = [C.AFFECT_LABELS[name] for name in C.AFFECT_COLS]
    return pd.DataFrame(values, index=labels, columns=labels), total


@st.cache_data(show_spinner=False, max_entries=8)
def transition_persistence(filters: Filters) -> pd.DataFrame:
    """How often each state persists into the next problem, vs. its base rate.

    A persistence ratio above 1 means the state is "sticky": it recurs more often
    than its overall prevalence would predict.
    """
    matrix, total = affect_transitions(filters, normalize="raw")
    if matrix.empty:
        return pd.DataFrame()
    counts = matrix.to_numpy()
    base = counts.sum(axis=0) / counts.sum()
    persistence = np.diag(counts) / np.maximum(counts.sum(axis=1), 1)
    return pd.DataFrame({
        "state": matrix.index,
        "key": list(C.AFFECT_COLS),
        "persistence": persistence,
        "base_rate": base,
        "ratio": persistence / np.maximum(base, 1e-9),
        "pairs": counts.sum(axis=1).astype(int),
    })


# --------------------------------------------------------------------------
# Tab 3 -- autonomous research insights
#
# The analyses below are not part of the original brief. They exist because the
# mined `actions` timeline exposes constructs that the educational data mining
# literature treats as central -- off-task behaviour, gaming the system,
# help-seeking quality and disengagement risk -- and which the raw columns alone
# cannot express. Every threshold is a documented heuristic from config.py, and
# each chart states the assumption it rests on.
# --------------------------------------------------------------------------

#: Weights of the composite disengagement-risk index. Deliberately simple and
#: transparent: this is an exploratory screening signal, not a validated
#: psychometric instrument.
RISK_WEIGHTS = {
    "frustration": 0.25,
    "boredom": 0.25,
    "off_task_rate": 0.15,
    "gaming_rate": 0.15,
    "bottom_hint_rate": 0.10,
    "failure_rate": 0.10,
}


def _gaming_flags(frame: pd.DataFrame) -> np.ndarray:
    """Per-record "gaming the system" flag.

    Two well-established signatures are combined:

    * **guess-and-check** -- two or more answer attempts submitted less than
      :data:`config.FAST_ANSWER_GAP_MS` apart, i.e. faster than the problem could
      plausibly be re-read;
    * **hint abuse** -- hints clicked through faster than
      :data:`config.RAPID_HINT_GAP_MS`, ending at the bottom-out hint that gives
      the answer away.
    """
    fast = frame["n_fast_answers"].to_numpy() > 0
    rapid = frame["n_rapid_hints"].to_numpy() > 0
    bottom = frame["bottom_hint"].to_numpy() == 1
    return fast | (rapid & bottom)


@st.cache_data(show_spinner=False, max_entries=8)
def off_task_summary(filters: Filters) -> dict:
    """Off-task behaviour estimated from within-problem action gaps.

    A pause of :data:`config.OFF_TASK_MIN_GAP_MS`--:data:`config.OFF_TASK_MAX_GAP_MS`
    while a problem is open is counted as off-task. Longer pauses are treated as
    the student having left the session entirely (problems are often left open
    overnight) and are reported separately rather than inflating the estimate.
    """
    frame = _select(INSIGHT_COLUMNS, filters)
    if frame.empty:
        return {"rows": 0}

    off_task = frame["off_task_s"].to_numpy()
    has_off_task = off_task > 0
    abandoned = frame["abandoned_gap_s"].to_numpy() > 0

    # Mean affect on off-task vs. on-task records: does disengagement look bored?
    contrast = {}
    for name in C.AFFECT_COLS:
        values = frame[name].to_numpy()
        contrast[name] = {
            "off_task": float(np.nanmean(values[has_off_task])) if has_off_task.any() else float("nan"),
            "on_task": float(np.nanmean(values[~has_off_task])) if (~has_off_task).any() else float("nan"),
        }

    return {
        "rows": len(frame),
        "off_task_share": float(has_off_task.mean()),
        "abandoned_share": float(abandoned.mean()),
        "median_off_task_s": float(np.median(off_task[has_off_task])) if has_off_task.any() else 0.0,
        "total_off_task_hours": float(off_task.sum() / 3600),
        # Eventual success is the fair comparison here. `correct_binary` is 1
        # only for a first-attempt success, which a long mid-problem pause almost
        # always rules out -- comparing it across these groups would be circular.
        "solved_when_off_task": float(frame["solved_eventually"].to_numpy()[has_off_task].mean())
        if has_off_task.any() else float("nan"),
        "solved_when_on_task": float(frame["solved_eventually"].to_numpy()[~has_off_task].mean())
        if (~has_off_task).any() else float("nan"),
        "affect_contrast": contrast,
    }


@st.cache_data(show_spinner=False, max_entries=8)
def gaming_summary(filters: Filters) -> dict:
    """Prevalence of gaming behaviour and how it co-occurs with affect."""
    frame = _select(INSIGHT_COLUMNS, filters)
    if frame.empty:
        return {"rows": 0}

    gaming = _gaming_flags(frame)
    solved = frame["solved_eventually"].to_numpy()
    contrast = {}
    for name in C.AFFECT_COLS:
        values = frame[name].to_numpy()
        contrast[name] = {
            "gaming": float(np.nanmean(values[gaming])) if gaming.any() else float("nan"),
            "normal": float(np.nanmean(values[~gaming])) if (~gaming).any() else float("nan"),
        }
    return {
        "rows": len(frame),
        "gaming_share": float(gaming.mean()),
        "fast_answer_share": float((frame["n_fast_answers"].to_numpy() > 0).mean()),
        "hint_abuse_share": float(
            ((frame["n_rapid_hints"].to_numpy() > 0) & (frame["bottom_hint"].to_numpy() == 1)).mean()
        ),
        "solved_when_gaming": float(solved[gaming].mean()) if gaming.any() else float("nan"),
        "solved_otherwise": float(solved[~gaming].mean()) if (~gaming).any() else float("nan"),
        "affect_contrast": contrast,
    }


@st.cache_data(show_spinner=False, max_entries=8)
def help_seeking_efficiency(filters: Filters) -> pd.DataFrame:
    """Does asking for help pay off -- and does *how* you ask matter?

    Splits help-seeking into four behavioural strategies and reports the success
    rate and mean affect of each. The key comparison is "read the hints" versus
    "clicked straight through them": both request help, but only one is learning
    from it.
    """
    frame = _select(INSIGHT_COLUMNS, filters)
    if frame.empty:
        return pd.DataFrame()

    hints = frame["hint_count"].to_numpy()
    rapid = frame["n_rapid_hints"].to_numpy() > 0
    bottom = frame["bottom_hint"].to_numpy() == 1
    attempts = frame["attempt_count"].to_numpy()

    strategy = np.select(
        [
            hints == 0,
            (hints > 0) & rapid & bottom,
            (hints > 0) & bottom,
            (hints > 0),
        ],
        ["No help used", "Clicked through to answer", "Used all hints", "Read some hints"],
        default="Other",
    )

    working = pd.DataFrame({
        "strategy": pd.Categorical(
            strategy,
            categories=["No help used", "Read some hints", "Used all hints",
                        "Clicked through to answer"],
            ordered=True,
        ),
        "solved": frame["solved_eventually"].to_numpy(),
        "first_try": frame["correct_binary"].to_numpy(),
        "attempts": attempts,
        **{name: frame[name].to_numpy() for name in C.AFFECT_COLS},
    })
    grouped = working.groupby("strategy", observed=True).agg(
        records=("solved", "size"),
        solved_rate=("solved", "mean"),
        first_try_rate=("first_try", "mean"),
        mean_attempts=("attempts", "mean"),
        **{name: (name, "mean") for name in C.AFFECT_COLS},
    ).reset_index()
    grouped["share"] = grouped["records"] / grouped["records"].sum()
    return grouped


def _next_same_skill_success(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Success on the student's *next problem of the same skill*.

    Returns ``(next_correct, valid)`` aligned to ``frame``'s rows.

    This exists because no on-problem outcome can measure the value of help in
    ASSISTments: the tutor does not release a problem until it is answered
    correctly, so `solved_eventually` is ~100% for anyone who engages with hints,
    while `correct` is ~0% for them by definition. The literature's answer is to
    look at *transfer* -- whether the student then gets the next problem on that
    skill right unaided.

    Only skill-tagged rows can participate, since same-skill adjacency is the
    whole point.
    """
    codes = frame["skill"].cat.codes.to_numpy()
    users = frame["user_id"].to_numpy()
    steps = frame["seq_index"].to_numpy()
    correct = frame["correct_binary"].to_numpy()

    # Order by (student, skill, position in the student's timeline) so that
    # "next" means the next attempt at the same skill.
    order = np.lexsort((steps, codes, users))
    next_correct = np.full(len(frame), -1, dtype="int8")
    valid = np.zeros(len(frame), dtype=bool)

    ordered_users, ordered_codes = users[order], codes[order]
    same_pair = (
        (ordered_users[:-1] == ordered_users[1:])
        & (ordered_codes[:-1] == ordered_codes[1:])
        & (ordered_codes[:-1] >= 0)
    )
    positions = order[:-1][same_pair]
    next_correct[positions] = correct[order[1:][same_pair]]
    valid[positions] = True
    return next_correct, valid


@st.cache_data(show_spinner=False, max_entries=6)
def transfer_after_behaviour(filters: Filters, grouping: str = "help") -> pd.DataFrame:
    """Next-same-skill success rate, grouped by behaviour on the current problem.

    ``grouping`` is either ``"help"`` (help-seeking strategy) or ``"gaming"``.
    This is the defensible measure of whether a behaviour paid off, since the
    on-problem outcome is structurally determined (see
    :func:`_next_same_skill_success`).
    """
    frame = _select(INSIGHT_COLUMNS, filters)
    if frame.empty:
        return pd.DataFrame()

    next_correct, valid = _next_same_skill_success(frame)
    if not valid.any():
        return pd.DataFrame()

    if grouping == "gaming":
        labels = np.where(_gaming_flags(frame), "Gaming", "Not gaming")
        categories = ["Not gaming", "Gaming"]
    else:
        hints = frame["hint_count"].to_numpy()
        rapid = frame["n_rapid_hints"].to_numpy() > 0
        bottom = frame["bottom_hint"].to_numpy() == 1
        labels = np.select(
            [hints == 0, (hints > 0) & rapid & bottom, (hints > 0) & bottom, hints > 0],
            ["No help used", "Clicked through to answer", "Used all hints",
             "Read some hints"],
            default="Other",
        )
        categories = ["No help used", "Read some hints", "Used all hints",
                      "Clicked through to answer"]

    working = pd.DataFrame({
        "group": pd.Categorical(labels[valid], categories=categories, ordered=True),
        "next_correct": next_correct[valid],
    })
    grouped = working.groupby("group", observed=True).agg(
        pairs=("next_correct", "size"),
        next_success=("next_correct", "mean"),
    ).reset_index()
    return grouped


@st.cache_data(show_spinner=False, max_entries=8)
def response_time_affect_profile(filters: Filters, n_bins: int = 12) -> pd.DataFrame:
    """Mean affect across response-time bands.

    Boredom and confusion are expected to diverge here: confusion should rise
    with genuine struggle (long responses), while boredom concentrates in the
    very fastest responses, where students are clicking rather than thinking.
    Bands are quantiles of ``ms_first_response``, so each holds a similar number
    of records.
    """
    frame = _select(INSIGHT_COLUMNS, filters)
    if frame.empty:
        return pd.DataFrame()

    times = frame["ms_first_response"].to_numpy().astype("float64")
    valid = np.isfinite(times) & (times >= 0)
    if valid.sum() < n_bins * 10:
        return pd.DataFrame()

    quantiles = np.unique(np.quantile(times[valid], np.linspace(0, 1, n_bins + 1)))
    if len(quantiles) < 3:
        return pd.DataFrame()
    bands = pd.cut(times, bins=quantiles, include_lowest=True, duplicates="drop")

    working = frame[
        list(C.AFFECT_COLS) + ["correct_binary", "solved_eventually", "hint_count"]
    ].copy()
    working["band"] = bands
    grouped = working.groupby("band", observed=True).agg(
        records=("correct_binary", "size"),
        correct_rate=("correct_binary", "mean"),
        solved_rate=("solved_eventually", "mean"),
        mean_hints=("hint_count", "mean"),
        **{name: (name, "mean") for name in C.AFFECT_COLS},
    ).reset_index()

    grouped["band_mid_s"] = [
        (interval.left + interval.right) / 2000 for interval in grouped["band"]
    ]
    def _stamp(ms: float) -> str:
        """Compact duration label: the top band spans days, the first seconds."""
        seconds = max(ms, 0) / 1000
        if seconds < 90:
            return f"{seconds:.0f}s"
        if seconds < 5400:
            return f"{seconds / 60:.0f}m"
        return f"{seconds / 3600:.0f}h"

    grouped["band_label"] = [
        f"{_stamp(interval.left)}-{_stamp(interval.right)}" for interval in grouped["band"]
    ]
    return grouped.drop(columns=["band"])


@st.cache_data(show_spinner=False, max_entries=8)
def student_risk_index(
    filters: Filters, min_problems: int = 30, top_n: int = 25
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Composite disengagement-risk score per student.

    Six per-student rates (see :data:`RISK_WEIGHTS`) are z-scored across the
    filtered cohort and combined into a weighted index, then rescaled to 0-100.
    Because it is a *relative* score, it identifies who stands out within this
    selection -- it is a screening aid for researchers, not a diagnosis.

    Returns ``(all_students, highest_risk)``.
    """
    frame = _select(INSIGHT_COLUMNS, filters)
    if frame.empty:
        return pd.DataFrame(), pd.DataFrame()

    working = pd.DataFrame({
        "user_id": frame["user_id"].to_numpy(),
        "correct": frame["correct_binary"].to_numpy(),
        "solved": frame["solved_eventually"].to_numpy(),
        "off_task": (frame["off_task_s"].to_numpy() > 0).astype("int8"),
        "gaming": _gaming_flags(frame).astype("int8"),
        "bottom": (frame["bottom_hint"].to_numpy() == 1).astype("int8"),
        **{name: frame[name].to_numpy() for name in C.AFFECT_COLS},
    })
    grouped = working.groupby("user_id", sort=False).agg(
        problems=("correct", "size"),
        correct_rate=("correct", "mean"),
        solved_rate=("solved", "mean"),
        off_task_rate=("off_task", "mean"),
        gaming_rate=("gaming", "mean"),
        bottom_hint_rate=("bottom", "mean"),
        **{name: (name, "mean") for name in C.AFFECT_COLS},
    )
    grouped = grouped[grouped["problems"] >= min_problems]
    if grouped.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Failure means never solving the problem at all, not merely needing a
    # second attempt -- otherwise every diligent student who uses hints scores
    # as "at risk".
    grouped["failure_rate"] = 1 - grouped["solved_rate"]
    score = np.zeros(len(grouped), dtype="float64")
    for name, weight in RISK_WEIGHTS.items():
        values = grouped[name].to_numpy(dtype="float64")
        spread = np.nanstd(values)
        z = np.zeros_like(values) if spread == 0 else (values - np.nanmean(values)) / spread
        score += weight * np.nan_to_num(z)

    # Rescale to a 0-100 band so the number is readable without a stats table.
    low, high = np.percentile(score, [1, 99])
    grouped["risk_index"] = np.clip((score - low) / max(high - low, 1e-9), 0, 1) * 100
    grouped = grouped.reset_index()
    return grouped, grouped.nlargest(top_n, "risk_index")


# --------------------------------------------------------------------------
# Tab 4 -- data explorer
# --------------------------------------------------------------------------

#: Column groups offered in the Explorer's visibility toggles.
COLUMN_GROUPS: dict[str, tuple[str, ...]] = {
    "Identifiers": (
        "row_id", "problem_log_id", "user_id", "problem_id", "assignment_id",
        "assistment_id", "school_id", "teacher_id", "student_class_id",
        "sequence_id", "base_sequence_id", "template_id", "skill_id",
    ),
    "Context": (
        "skill", "problem_type", "tutor_mode", "type", "original", "position",
        "start_time", "end_time",
    ),
    "Performance": (
        "correct", "correct_binary", "solved_eventually", "hint_count", "bottom_hint",
        "attempt_count", "ms_first_response", "overlap_time", "first_action",
        "answer_id", "answer_text",
    ),
    "Affect": tuple(C.AFFECT_COLS) + ("dominant_affect", "prev_dominant_affect"),
    "Mined behaviour": (
        "n_actions", "n_answer_actions", "n_hint_actions", "n_scaffold_actions",
        "n_resume_actions", "off_task_s", "abandoned_gap_s", "max_action_gap_s",
        "action_span_s", "n_fast_answers", "n_rapid_hints",
        "n_correct_answers", "n_wrong_answers",
    ),
    "Longitudinal": ("seq_index", "gap_prev_s", "new_session", "prior_correct_rate"),
}

#: Sensible default column selection.
DEFAULT_EXPLORER_COLUMNS = (
    "user_id", "problem_id", "skill", "start_time", "correct", "hint_count",
    "attempt_count", "ms_first_response", "boredom", "frustration",
    "confusion", "concentration", "off_task_s",
)

#: Columns that can be sorted on. Each is loaded on demand, so the list is kept
#: to genuinely useful keys rather than every column in the schema.
SORTABLE_COLUMNS = (
    "row_id", "user_id", "problem_id", "start_time", "correct", "hint_count",
    "attempt_count", "ms_first_response", "overlap_time", "seq_index",
    "off_task_s", "abandoned_gap_s", "n_fast_answers", "gap_prev_s",
) + tuple(C.AFFECT_COLS)


@st.cache_data(show_spinner=False, max_entries=4)
def explorer_order(
    filters: Filters, sort_by: str = "row_id", ascending: bool = True
) -> np.ndarray:
    """``row_id`` values of the filtered rows, in display order."""
    mask = _filter_mask(filters)
    row_ids = load_single_column("row_id").to_numpy()
    if mask is not None:
        row_ids = row_ids[mask]

    if sort_by != "row_id":
        keys = load_single_column(sort_by).to_numpy()
        if mask is not None:
            keys = keys[mask]
        # mergesort is stable, so equal keys keep dataset order -- reproducible
        # paging instead of rows shuffling between requests.
        order = np.argsort(keys, kind="mergesort")
        if not ascending:
            order = order[::-1]
        row_ids = row_ids[order]
    elif not ascending:
        row_ids = row_ids[::-1]
    return row_ids


@st.cache_data(show_spinner=False, max_entries=12)
def explorer_page(row_ids: tuple[int, ...], columns: tuple[str, ...]) -> pd.DataFrame:
    """Fetch the requested columns for exactly the rows on the current page.

    Uses a Parquet predicate on ``row_id`` so a 100-row page never materialises
    more than 100 rows, whatever the size of the filtered selection.
    """
    if not row_ids:
        return pd.DataFrame(columns=list(columns))

    wanted = tuple(dict.fromkeys(("row_id",) + columns))
    table = _dataset().to_table(
        columns=list(wanted),
        filter=pc.field("row_id").isin(list(row_ids)),
    )
    frame = table.to_pandas()
    # Restore the requested page order (the scan returns dataset order).
    order = pd.Categorical(frame["row_id"], categories=list(row_ids), ordered=True)
    frame = frame.assign(_order=order).sort_values("_order").drop(columns="_order")
    keep = [c for c in columns if c in frame.columns]
    return frame[keep].reset_index(drop=True)


def export_frame(
    filters: Filters, columns: tuple[str, ...], sort_by: str, ascending: bool, limit: int
) -> tuple[pd.DataFrame, int, bool]:
    """Materialise up to ``limit`` filtered rows for CSV download.

    Returns ``(frame, total_matching, was_truncated)``.
    """
    row_ids = explorer_order(filters, sort_by, ascending)
    total = len(row_ids)
    truncated = total > limit
    selected = tuple(int(v) for v in row_ids[:limit])
    return explorer_page(selected, columns), total, truncated
