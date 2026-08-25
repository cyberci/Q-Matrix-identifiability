"""
One-off conversion of the 3 GB ASSISTments CSV into an analysis-ready Parquet
dataset.

Why this module exists
----------------------
The raw file is ~3 GB of CSV in which the single largest column (``actions``)
contains an embedded YAML document *with newlines and doubled quotes inside the
quoted field*. Reading it naively is slow, and holding it in memory is not an
option on a normal laptop. This module therefore:

1. **Streams** the CSV in bounded chunks -- peak memory stays in the hundreds of
   MB regardless of file size.
2. **Mines the ``actions`` blob** for behavioural features before discarding it.
   The blob encodes the *relative millisecond offset* of every student action,
   which makes off-task time, guess-and-check behaviour and hint-spamming
   directly measurable. (Verified during development: extracted hint counts match
   the dataset's own ``hint_count`` column exactly, and answer counts match
   ``attempt_count`` for 99.7% of rows.)
3. **Routes rows into student buckets** (``user_id % N_BUCKETS``) so each bucket
   owns a disjoint set of students. Each bucket is then small enough to sort in
   RAM, producing a globally student-contiguous, time-ordered dataset -- the
   precondition for computing affective *state transitions* between a student's
   consecutive problems.
4. **Downcasts aggressively** (int8/int16/int32, float32) and writes zstd
   Parquet, shrinking the dataset by roughly an order of magnitude.

Run standalone with::

    python -m assistments_dashboard.ingest
"""

from __future__ import annotations

import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from . import config as C

# --------------------------------------------------------------------------
# actions-blob parsing
# --------------------------------------------------------------------------

#: Matches ``- - <verb>`` optionally followed by an indented ``- <number>`` line.
#: The number is either an absolute epoch (the ``start``/``resume`` markers) or a
#: millisecond offset measured from the moment the problem was opened.
_ACTION_RE = re.compile(r"- - (\w+)(?:\s*\n\s+- (\d+))?(?:\s*\n\s+- (true|false))?")

#: Anything at or above this magnitude is a wall-clock epoch in ms, not an offset.
_EPOCH_FLOOR = 10 ** 12

#: Column layout of the array returned by :func:`parse_actions`.
ACTION_FEATURES = [
    "n_answer_actions",
    "n_hint_actions",
    "n_scaffold_actions",
    "n_resume_actions",
    "n_actions",
    "max_action_gap_s",
    "off_task_s",
    "abandoned_gap_s",
    "action_span_s",
    "n_fast_answers",
    "n_rapid_hints",
    "n_correct_answers",
    "n_wrong_answers",
]


def parse_actions(blobs: Iterable[str | float]) -> np.ndarray:
    """Extract behavioural features from a sequence of raw ``actions`` blobs.

    Returns an ``(n, len(ACTION_FEATURES))`` int64 array. Time-valued features are
    returned in **seconds** (not ms): students routinely leave a problem open
    overnight, which would overflow an int32 millisecond counter.

    Parameters
    ----------
    blobs:
        Raw strings from the ``actions`` column. Non-strings (missing values)
        yield an all-zero feature row.
    """
    blobs = list(blobs)
    out = np.zeros((len(blobs), len(ACTION_FEATURES)), dtype=np.int64)

    # Hoist lookups out of the hot loop -- this runs ~10M times.
    findall = _ACTION_RE.findall
    off_min = C.OFF_TASK_MIN_GAP_MS
    off_max = C.OFF_TASK_MAX_GAP_MS
    fast_gap = C.FAST_ANSWER_GAP_MS
    hint_gap = C.RAPID_HINT_GAP_MS

    for i, blob in enumerate(blobs):
        if not isinstance(blob, str):
            continue

        n_answer = n_hint = n_scaffold = n_resume = 0
        n_right = n_wrong = 0
        verbs: list[str] = []
        offsets: list[int] = []

        for verb, value, verdict in findall(blob):
            if verb == "answer":
                n_answer += 1
                # The verdict is the answer action's own correctness flag. Unlike
                # the `correct` column -- which is 1 only for a first-attempt
                # success -- this reveals whether the student *ever* solved the
                # problem, which is the only fair outcome to compare across
                # help-seeking strategies.
                if verdict == "true":
                    n_right += 1
                elif verdict == "false":
                    n_wrong += 1
            elif verb == "hint":
                n_hint += 1
            elif verb == "scaffold":
                n_scaffold += 1
            elif verb == "resume":
                n_resume += 1

            if value:
                num = int(value)
                # Absolute epochs mark problem start / session resume; they are
                # not positions on the within-problem timeline.
                if num < _EPOCH_FLOOR:
                    verbs.append(verb)
                    offsets.append(num)

        max_gap = off_task = abandoned = fast = rapid = 0
        span = offsets[-1] if offsets else 0

        for j in range(1, len(offsets)):
            gap = offsets[j] - offsets[j - 1]
            if gap < 0:
                # A `resume` restarts the clock, so offsets can step backwards.
                continue
            if gap > max_gap:
                max_gap = gap
            if gap >= off_min:
                if gap <= off_max:
                    off_task += gap
                elif gap > abandoned:
                    abandoned = gap

            verb = verbs[j]
            prev = verbs[j - 1]
            if gap < fast_gap and verb == "answer" and prev == "answer":
                fast += 1
            elif gap < hint_gap and verb == "hint" and prev == "hint":
                rapid += 1

        out[i] = (
            n_answer, n_hint, n_scaffold, n_resume,
            n_answer + n_hint + n_scaffold,
            max_gap // 1000, off_task // 1000, abandoned // 1000, span // 1000,
            fast, rapid, n_right, n_wrong,
        )

    return out


# --------------------------------------------------------------------------
# dtype policy
# --------------------------------------------------------------------------

#: Columns read as text; everything else is inferred then explicitly downcast.
_TEXT_COLS = {
    "skill": "string", "problem_type": "string", "tutor_mode": "string",
    "type": "string", "start_time": "string", "end_time": "string",
    "actions": "string", "answer_text": "string", "first_action": "string",
}

#: ``column -> (numpy dtype, fill value for missing)``. Missing identifiers are
#: stored as -1 rather than NaN so the columns stay integral (and 4x smaller).
_INT_SPEC: dict[str, tuple[str, int]] = {
    "problem_log_id": ("int64", -1),
    "problem_id": ("int32", -1),
    "user_id": ("int32", -1),
    "assignment_id": ("int32", -1),
    "assistment_id": ("int32", -1),
    "sequence_id": ("int32", -1),
    "base_sequence_id": ("int32", -1),
    "student_class_id": ("int32", -1),
    "teacher_id": ("int32", -1),
    "school_id": ("int32", -1),
    "template_id": ("int32", -1),
    "answer_id": ("int32", -1),
    "position": ("int32", -1),
    "skill_id": ("int32", -1),
    "original": ("int8", -1),
    "bottom_hint": ("int8", -1),
    "hint_count": ("int16", 0),
    "attempt_count": ("int16", 0),
    "ms_first_response": ("int32", 0),
    "overlap_time": ("int32", 0),
}

#: Columns dropped outright: ``problemlogid`` duplicates ``problem_log_id``
#: exactly, and ``actions`` is replaced by the mined features above.
_DROP_COLS = ["problemlogid", "actions"]

#: Maps the raw ``first_action`` code to a readable label.
_FIRST_ACTION_LABELS = {0: "attempt", 1: "hint", 2: "scaffold"}


def _to_int(series: pd.Series, dtype: str, fill: int, stats: dict) -> pd.Series:
    """Clip-and-cast ``series`` to ``dtype``, recording any lossy clipping."""
    numeric = pd.to_numeric(series, errors="coerce")
    info = np.iinfo(dtype)
    if len(numeric):
        out_of_range = int(((numeric > info.max) | (numeric < info.min)).sum())
        if out_of_range:
            key = str(series.name)
            stats[key] = stats.get(key, 0) + out_of_range
            numeric = numeric.clip(info.min, info.max)
    return numeric.fillna(fill).astype(dtype)


def _build_stage_schema() -> pa.Schema:
    """Explicit Arrow schema for the staging files.

    Pinning the schema keeps every chunk byte-compatible, which is what allows a
    single ``ParquetWriter`` per bucket to append chunk after chunk.
    """
    fields: list[tuple[str, pa.DataType]] = [
        ("problem_log_id", pa.int64()),
        ("user_id", pa.int32()),
        ("problem_id", pa.int32()),
        ("assignment_id", pa.int32()),
        ("assistment_id", pa.int32()),
        ("sequence_id", pa.int32()),
        ("base_sequence_id", pa.int32()),
        ("student_class_id", pa.int32()),
        ("teacher_id", pa.int32()),
        ("school_id", pa.int32()),
        ("template_id", pa.int32()),
        ("answer_id", pa.int32()),
        ("position", pa.int32()),
        ("skill_id", pa.int32()),
        ("skill", pa.string()),
        ("problem_type", pa.string()),
        ("tutor_mode", pa.string()),
        ("type", pa.string()),
        ("first_action", pa.string()),
        ("answer_text", pa.string()),
        ("start_time", pa.timestamp("ms")),
        ("end_time", pa.timestamp("ms")),
        ("original", pa.int8()),
        ("bottom_hint", pa.int8()),
        ("hint_count", pa.int16()),
        ("attempt_count", pa.int16()),
        ("ms_first_response", pa.int32()),
        ("overlap_time", pa.int32()),
        ("correct", pa.float32()),
        ("correct_binary", pa.int8()),
        ("solved_eventually", pa.int8()),
    ]
    fields += [(name, pa.float32()) for name in C.AFFECT_COLS]
    fields += [("dominant_affect", pa.int8())]
    fields += [(name, pa.int32()) for name in ACTION_FEATURES]
    return pa.schema(fields)


STAGE_SCHEMA = _build_stage_schema()

#: Timestamp columns, normalised to millisecond resolution.
_TIME_COLS = ("start_time", "end_time")


def _prepare_chunk(chunk: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Type, rename and feature-engineer a single CSV chunk."""
    # --- behavioural features mined from the raw actions blob ----------------
    features = parse_actions(chunk["actions"].to_numpy())
    chunk = chunk.drop(columns=[c for c in _DROP_COLS if c in chunk.columns])
    int32_max = np.iinfo("int32").max
    for idx, name in enumerate(ACTION_FEATURES):
        chunk[name] = np.clip(features[:, idx], 0, int32_max).astype("int32")

    # --- affect detector columns -------------------------------------------
    chunk = chunk.rename(columns=C.AFFECT_RENAME)
    for name in C.AFFECT_COLS:
        chunk[name] = pd.to_numeric(chunk[name], errors="coerce").astype("float32")

    # The four detectors are independent confidences rather than a softmax, so
    # "dominant state" is the arg-max -- a standard, explicitly documented
    # heuristic for summarising a multi-detector affect vector.
    affect_matrix = chunk[C.AFFECT_COLS].to_numpy(dtype="float32", copy=True)
    filled = np.nan_to_num(affect_matrix, nan=-1.0)
    dominant = np.argmax(filled, axis=1).astype("int8")
    # -1 == "undetermined": no state carries any confidence, so an arg-max would
    # be arbitrary rather than informative.
    dominant[filled.max(axis=1) <= 0] = -1
    chunk["dominant_affect"] = dominant

    # --- performance -------------------------------------------------------
    chunk["correct"] = pd.to_numeric(chunk["correct"], errors="coerce").astype("float32")
    # The dataset documentation is explicit: treat anything below 1 as incorrect
    # when `correct` is a dependent variable (values in (0,1) are partial credit
    # awarded for solving only after hints/attempts).
    chunk["correct_binary"] = (chunk["correct"] >= 1.0).astype("int8")
    # Eventual success, recovered from the action verdicts. Validated during
    # development: P(solved_eventually | correct_binary == 1) == 1.0 exactly.
    chunk["solved_eventually"] = (chunk["n_correct_answers"] > 0).astype("int8")

    # --- identifiers and counters ------------------------------------------
    for name, (dtype, fill) in _INT_SPEC.items():
        if name in chunk.columns:
            chunk[name] = _to_int(chunk[name], dtype, fill, stats)

    # --- timestamps --------------------------------------------------------
    # ISO8601 parsing handles `end_time`'s fractional seconds and `start_time`'s
    # lack of them in one fast pass. A few rows carry sub-millisecond precision,
    # so we truncate explicitly rather than let Arrow reject the cast.
    for name in _TIME_COLS:
        parsed = pd.to_datetime(chunk[name], format="ISO8601", errors="coerce")
        chunk[name] = parsed.dt.floor("ms").astype("datetime64[ms]")

    # --- categorical text --------------------------------------------------
    chunk["first_action"] = (
        pd.to_numeric(chunk["first_action"], errors="coerce")
        .map(_FIRST_ACTION_LABELS)
        .astype("string")
    )
    for name in ("skill", "problem_type", "tutor_mode", "type", "answer_text"):
        stripped = chunk[name].astype("string").str.strip()
        chunk[name] = stripped.replace({"": pd.NA})

    return chunk


# --------------------------------------------------------------------------
# per-student sequence features (phase B)
# --------------------------------------------------------------------------

def _add_sequence_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add within-student longitudinal features to a *student-complete* frame.

    ``df`` must contain every row for each student it mentions, sorted by
    ``(user_id, start_time)``. Because each staging bucket owns a disjoint set of
    students by construction, that holds for every bucket independently.
    """
    grp = df.groupby("user_id", sort=False, observed=True)
    int32_max = np.iinfo("int32").max

    # Position of the problem within the student's whole year of work.
    df["seq_index"] = grp.cumcount().astype("int32")

    # Idle time between finishing the previous problem and opening this one.
    prev_end = grp["end_time"].shift(1)
    gap = (df["start_time"] - prev_end).dt.total_seconds()
    df["gap_prev_s"] = gap.fillna(-1).clip(-1, int32_max).astype("int32")

    # A long idle gap means a different working session; affective state is not
    # meaningfully "carried" across such a boundary, so transitions stop there.
    new_session = gap.isna() | (gap > C.SESSION_BREAK_S)
    df["new_session"] = new_session.astype("int8")

    prev_dominant = grp["dominant_affect"].shift(1)
    df["prev_dominant_affect"] = (
        prev_dominant.where(~new_session, -1).fillna(-1).astype("int8")
    )

    # Prior success rate *excluding* the current problem -- a leakage-free
    # predictor for the risk model on the Insights tab. Cast to int32 before the
    # cumulative sum: an int8 cumsum overflows past 127 correct answers.
    correct32 = df["correct_binary"].astype("int32")
    prior_correct = correct32.groupby(df["user_id"], sort=False).cumsum() - correct32
    prior_n = df["seq_index"].to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        prior_rate = np.where(
            prior_n > 0,
            prior_correct.to_numpy() / np.maximum(prior_n, 1),
            np.nan,
        )
    df["prior_correct_rate"] = prior_rate.astype("float32")

    return df


def _final_schema() -> pa.Schema:
    """Arrow schema of the published dataset (staging + sequence features)."""
    fields = list(STAGE_SCHEMA)
    fields += [
        pa.field("seq_index", pa.int32()),
        pa.field("gap_prev_s", pa.int32()),
        pa.field("new_session", pa.int8()),
        pa.field("prev_dominant_affect", pa.int8()),
        pa.field("prior_correct_rate", pa.float32()),
        pa.field("row_id", pa.int32()),
    ]
    return pa.schema(fields)


FINAL_SCHEMA = _final_schema()


# --------------------------------------------------------------------------
# orchestration
# --------------------------------------------------------------------------

@dataclass
class IngestReport:
    """Summary of a conversion run, persisted to ``manifest.json``."""

    rows: int = 0
    csv_bytes: int = 0
    parquet_bytes: int = 0
    seconds: float = 0.0
    schema_version: int = C.SCHEMA_VERSION
    distinct: dict = field(default_factory=dict)
    date_range: list = field(default_factory=list)
    clipped: dict = field(default_factory=dict)
    parts: int = 0

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=2, default=str)


def read_manifest() -> dict:
    """Return the stored conversion manifest, or an empty dict."""
    try:
        return json.loads(C.MANIFEST_PATH.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def is_cache_valid() -> bool:
    """True when a complete, current-schema Parquet dataset already exists."""
    if not C.PARQUET_DIR.exists() or not C.MANIFEST_PATH.exists():
        return False
    manifest = read_manifest()
    if manifest.get("schema_version") != C.SCHEMA_VERSION:
        return False
    return manifest.get("rows", 0) > 0 and any(C.PARQUET_DIR.glob("*.parquet"))


def bucket_of(user_ids: np.ndarray) -> np.ndarray:
    """Student bucket assignment. Every row of a student lands in one bucket."""
    return (user_ids % C.N_BUCKETS).astype("int16")


def stage_chunk(
    prepared: pd.DataFrame,
    staging_dir: Path,
    tag: str,
    writers: dict[int, pq.ParquetWriter] | None = None,
) -> None:
    """Write one prepared chunk into the per-student staging buckets.

    Two write strategies are supported so the same routine serves both the
    normal single-process conversion and a resumable, multi-invocation one:

    * ``writers is not None`` -- keep one long-lived ``ParquetWriter`` per bucket
      and append row groups to it. One file per bucket; used by
      :func:`build_parquet`.
    * ``writers is None`` -- write a standalone ``bucket-NNN-<tag>.parquet`` per
      call. :func:`finalise_buckets` globs and merges them, so a conversion can
      be stopped and resumed between chunks.
    """
    assignment = bucket_of(prepared["user_id"].to_numpy())
    for bucket in np.unique(assignment):
        part = prepared.loc[assignment == bucket]
        table = pa.Table.from_pandas(part, schema=STAGE_SCHEMA, preserve_index=False)
        if writers is None:
            pq.write_table(
                table,
                staging_dir / f"bucket-{int(bucket):03d}-{tag}.parquet",
                compression=C.PARQUET_COMPRESSION,
            )
            continue
        writer = writers.get(int(bucket))
        if writer is None:
            writer = pq.ParquetWriter(
                staging_dir / f"bucket-{int(bucket):03d}.parquet",
                STAGE_SCHEMA,
                compression=C.PARQUET_COMPRESSION,
            )
            writers[int(bucket)] = writer
        writer.write_table(table)


def group_staged_files(staging_dir: Path) -> dict[int, list[Path]]:
    """Map bucket index -> its staged files, regardless of write strategy."""
    groups: dict[int, list[Path]] = {}
    for path in sorted(staging_dir.glob("bucket-*.parquet")):
        index = int(path.stem.split("-")[1])
        groups.setdefault(index, []).append(path)
    return groups


def finalise_buckets(
    staging_dir: Path,
    publish_dir: Path,
    buckets: Iterable[int] | None = None,
    report: Callable[[str, float], None] | None = None,
) -> dict:
    """Sort each student bucket, add longitudinal features and publish it.

    Each bucket holds a disjoint, complete set of students, so sorting it in
    isolation yields a globally student-contiguous, time-ordered dataset without
    ever sorting the whole table.

    Returns per-bucket statistics; ``row_id`` assignment is deferred to
    :func:`assign_row_ids` because it depends on all buckets being present.
    """
    publish_dir.mkdir(parents=True, exist_ok=True)
    groups = group_staged_files(staging_dir)
    targets = sorted(groups) if buckets is None else [b for b in buckets if b in groups]
    stats: dict[int, dict] = {}

    for position, index in enumerate(targets):
        table = pq.ParquetDataset([str(p) for p in groups[index]]).read()
        df = table.to_pandas()
        del table
        df = df.sort_values(
            ["user_id", "start_time", "problem_log_id"], kind="mergesort"
        ).reset_index(drop=True)
        df = _add_sequence_features(df)
        # row_id is a placeholder here; assign_row_ids rewrites it once the
        # global ordering of parts is known.
        df["row_id"] = np.zeros(len(df), dtype="int32")

        pq.write_table(
            pa.Table.from_pandas(df, schema=FINAL_SCHEMA, preserve_index=False),
            publish_dir / f"part-{index:03d}.parquet",
            compression=C.PARQUET_COMPRESSION,
            row_group_size=C.ROW_GROUP_SIZE,
        )
        stats[index] = {
            "rows": len(df),
            "users": int(df["user_id"].nunique()),
            "min_date": str(df["start_time"].min()),
            "max_date": str(df["start_time"].max()),
        }
        if report:
            report(
                f"Finalised bucket {index} ({len(df):,} rows)",
                0.70 + 0.25 * (position + 1) / max(len(targets), 1),
            )
        del df
    return stats


def assign_row_ids(publish_dir: Path, report: Callable[[str, float], None] | None = None) -> int:
    """Stamp a contiguous global ``row_id`` across the published parts.

    ``row_id`` equals the row's absolute position when parts are read in sorted
    filename order, which is what lets the Data Explorer fetch extra columns for
    just the rows on screen instead of loading them for the whole table.
    """
    offset = 0
    parts = sorted(publish_dir.glob("part-*.parquet"))
    for position, path in enumerate(parts):
        table = pq.read_table(path)
        ids = pa.array(np.arange(offset, offset + table.num_rows, dtype="int32"))
        table = table.set_column(table.schema.get_field_index("row_id"), "row_id", ids)
        pq.write_table(
            table, path, compression=C.PARQUET_COMPRESSION, row_group_size=C.ROW_GROUP_SIZE
        )
        offset += table.num_rows
        if report:
            report(
                f"Indexed part {position + 1}/{len(parts)}",
                0.95 + 0.04 * (position + 1) / max(len(parts), 1),
            )
        del table
    return offset


def summarise_dataset(publish_dir: Path) -> tuple[int, dict, list]:
    """Exact distinct counts and date range, computed one part at a time."""
    keys = ("user_id", "problem_id", "school_id", "teacher_id", "skill")
    seen: dict[str, set] = {key: set() for key in keys}
    rows = 0
    min_date = max_date = None
    for path in sorted(publish_dir.glob("part-*.parquet")):
        table = pq.read_table(path, columns=list(keys) + ["start_time"])
        rows += table.num_rows
        for key in keys:
            column = table.column(key).drop_null().unique().to_pylist()
            # Ignore the missing-identifier sentinel so headline counts are real.
            seen[key].update(v for v in column if v != C.MISSING_ID)
        stamps = table.column("start_time").drop_null()
        if len(stamps):
            low = pc.min(stamps).as_py()
            high = pc.max(stamps).as_py()
            min_date = low if min_date is None else min(min_date, low)
            max_date = high if max_date is None else max(max_date, high)
        del table
    return rows, {key: len(values) for key, values in seen.items()}, [str(min_date), str(max_date)]


def publish(staging_dir: Path, seconds: float, csv_bytes: int, clipped: dict) -> IngestReport:
    """Swap a freshly finalised dataset into place and write the manifest."""
    publish_dir = C.CACHE_DIR / "_publish"
    rows, distinct, date_range = summarise_dataset(publish_dir)

    if C.PARQUET_DIR.exists():
        shutil.rmtree(C.PARQUET_DIR)
    publish_dir.rename(C.PARQUET_DIR)
    shutil.rmtree(staging_dir, ignore_errors=True)

    parquet_bytes = sum(f.stat().st_size for f in C.PARQUET_DIR.glob("*.parquet"))
    result = IngestReport(
        rows=rows,
        csv_bytes=csv_bytes,
        parquet_bytes=parquet_bytes,
        seconds=round(seconds, 1),
        distinct=distinct,
        date_range=date_range,
        clipped=clipped,
        parts=len(list(C.PARQUET_DIR.glob("part-*.parquet"))),
    )
    C.MANIFEST_PATH.write_text(result.to_json())
    return result


def build_parquet(
    csv_path: Path | None = None,
    progress: Callable[[str, float], None] | None = None,
) -> IngestReport:
    """Convert the raw CSV into the optimised Parquet dataset.

    Parameters
    ----------
    csv_path:
        Source CSV. Defaults to :func:`config.raw_csv_path`.
    progress:
        Optional ``(message, fraction)`` callback for UI progress reporting.
    """
    csv_path = Path(csv_path) if csv_path else C.raw_csv_path()
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Could not find {C.RAW_CSV_NAME}.\nLooked for: {csv_path}\n"
            + C.raw_csv_hint()
        )

    def report(message: str, fraction: float) -> None:
        print(f"[ingest] {fraction * 100:5.1f}%  {message}", flush=True)
        if progress:
            progress(message, fraction)

    started = time.time()
    csv_bytes = csv_path.stat().st_size
    C.CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Fresh staging area; the previously published dataset is left untouched
    # until the new one is complete, so a crash can never leave a half-built
    # cache that would be mistaken for a good one.
    for directory in (C.STAGING_DIR, C.CACHE_DIR / "_publish"):
        if directory.exists():
            shutil.rmtree(directory)
    C.STAGING_DIR.mkdir(parents=True, exist_ok=True)

    writers: dict[int, pq.ParquetWriter] = {}
    clipped: dict[str, int] = {}
    rows_total = 0

    report(f"Reading {csv_bytes / 1e9:.2f} GB CSV in {C.CHUNK_SIZE:,}-row chunks", 0.0)
    reader = pd.read_csv(
        csv_path,
        chunksize=C.CHUNK_SIZE,
        dtype=_TEXT_COLS,
        on_bad_lines="warn",
        engine="c",
    )

    try:
        for chunk_no, chunk in enumerate(reader):
            prepared = _prepare_chunk(chunk, clipped)
            rows_total += len(prepared)
            stage_chunk(prepared, C.STAGING_DIR, tag="0000", writers=writers)
            del prepared, chunk

            # Progress is estimated from rows read against a byte-derived
            # estimate of the total; capped at 68% because phase B follows.
            estimated = max(rows_total, int(csv_bytes / 300))
            if chunk_no % 5 == 0:
                report(
                    f"Converted {rows_total:,} rows",
                    min(0.68, 0.68 * rows_total / estimated),
                )
    finally:
        for writer in writers.values():
            writer.close()

    report(f"Sorting {rows_total:,} rows across {len(writers)} student buckets", 0.70)
    finalise_buckets(C.STAGING_DIR, C.CACHE_DIR / "_publish", report=report)
    assign_row_ids(C.CACHE_DIR / "_publish", report=report)

    result = publish(C.STAGING_DIR, time.time() - started, csv_bytes, clipped)
    report(
        f"Done: {result.rows:,} rows, {result.parquet_bytes / 1e6:.0f} MB Parquet "
        f"from {csv_bytes / 1e9:.2f} GB CSV in {result.seconds:.0f}s",
        1.0,
    )
    return result


if __name__ == "__main__":  # pragma: no cover
    build_parquet()
