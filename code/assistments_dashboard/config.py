"""
Central configuration for the ASSISTments 2012-13 Affect Dashboard.

Everything that a researcher might reasonably want to tune -- file locations,
dtype policy, heuristic thresholds and the affective colour language -- lives
here so that no magic numbers are buried in the analysis code.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

#: Project root (the folder that contains ``app.py``).
PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: Raw source file shipped by the ASSISTments team.
RAW_CSV_NAME = "2012-2013-data-with-predictions-4-final.csv"

#: Canonical home for raw corpora, one directory per release year. Keeping the
#: 3 GB source out of the project root matters for more than tidiness: editors
#: and language servers index the root, and several tools will happily try to
#: parse a multi-gigabyte CSV they find there.
DATASETS_DIR = PROJECT_ROOT / "datasets"

#: Directory of the 2012-13 release.
RAW_DATASET_DIR = DATASETS_DIR / "2012"

#: Where the optimised binary copy of the dataset is written.
CACHE_DIR = PROJECT_ROOT / "data_cache"

#: The optimised dataset is a *directory* of Parquet parts (a pyarrow dataset).
#: Each part holds a disjoint set of students, ordered by (user_id, start_time),
#: which is what makes the affective-transition analysis both correct and cheap.
PARQUET_DIR = CACHE_DIR / "assistments.parquet"

#: Scratch space used while converting; removed on success.
STAGING_DIR = CACHE_DIR / "_staging"

#: Small JSON sidecar describing the conversion (row counts, timings, version).
MANIFEST_PATH = CACHE_DIR / "manifest.json"


# --------------------------------------------------------------------------
# Corpus registry
# --------------------------------------------------------------------------

#: What each raw corpus contains, and therefore which views it can serve. The two
#: releases are NOT interchangeable, and pretending otherwise would be the worst
#: possible outcome for a research tool: the 2012-13 file ships a raw per-action
#: log (from which off-task and gaming timing are mined) but no outcome external
#: to the tutor; the 2017 competition release ships pre-computed process features
#: and an external state-test score, but no action log. Views declare what they
#: need and the registry answers whether a corpus can supply it.
CORPORA = {
    "2012": {
        "label": "2012-13 school data with affect",
        "directory": "2012",
        "filename": "2012-2013-data-with-predictions-4-final.csv",
        "academic_years": ["2012-2013"],
        "rows": 6_123_270,
        "detectors": 4,
        "capabilities": {
            "action_log": True,        # per-action timeline -> mined behaviour
            "mined_behaviour": True,
            "affect_detectors": True,
            "external_outcome": False,  # nothing measured outside the tutor
            "detector_inputs": False,   # detector feature set not shipped
            "cognitive_diagnosis": True,
        },
        "primary_use": "All six exploratory views and the cognitive diagnosis model.",
    },
    "2017": {
        "label": "2017 competition release (logs from 2004-06)",
        "directory": "2017",
        "filename": "anonymized_full_release_competition_dataset.csv",
        "academic_years": ["2004-2005", "2005-2006"],
        "rows": 942_816,
        "detectors": 6,
        "capabilities": {
            "action_log": False,
            "mined_behaviour": False,
            "affect_detectors": True,
            "external_outcome": True,   # MCAS state test score
            "detector_inputs": True,    # the detector feature set is shipped
            "cognitive_diagnosis": False,  # no skill-tag structure comparable to 2012-13
        },
        "primary_use": "Independent replication of the affect analyses, the "
                       "aggregate positive control, and detector reconstruction.",
    },
}

#: The corpus the exploratory views and the diagnosis model are built on.
DEFAULT_CORPUS = "2012"


def corpus_dir(key: str) -> Path:
    """Directory of a registered corpus."""
    return DATASETS_DIR / CORPORA[key]["directory"]


def corpus_csv(key: str) -> Path:
    """Raw CSV path of a registered corpus."""
    return corpus_dir(key) / CORPORA[key]["filename"]


def corpora_supporting(capability: str) -> list[str]:
    """Keys of the corpora that can serve a given capability."""
    return [k for k, v in CORPORA.items() if v["capabilities"].get(capability)]


#: Locations searched for the source CSV, in order. The first is canonical; the
#: rest are legacy layouts kept so an existing checkout keeps working after the
#: file is relocated.
RAW_CSV_CANDIDATES = (
    RAW_DATASET_DIR,          # canonical: datasets/2012/
    DATASETS_DIR,
    PROJECT_ROOT,             # legacy: project root
    PROJECT_ROOT / "data",    # legacy
    CACHE_DIR,                # legacy
)


def raw_csv_path() -> Path:
    """Locate the source CSV.

    Returns the canonical path when nothing is found, so the caller's error
    message names the place the file *should* be rather than the last place
    searched.
    """
    for directory in RAW_CSV_CANDIDATES:
        candidate = directory / RAW_CSV_NAME
        if candidate.exists():
            return candidate
    return RAW_DATASET_DIR / RAW_CSV_NAME


def raw_csv_hint() -> str:
    """Human-readable instruction for a missing source file."""
    rel = RAW_DATASET_DIR.relative_to(PROJECT_ROOT)
    return (f"Place `{RAW_CSV_NAME}` in `{rel}/` "
            f"(searched: {', '.join(str(d) for d in RAW_CSV_CANDIDATES)}).")


# --------------------------------------------------------------------------
# Ingestion tuning
# --------------------------------------------------------------------------

#: Bump this when the ingestion logic changes in a way that invalidates caches.
SCHEMA_VERSION = 4

#: Rows per CSV chunk. The raw file is ~3 GB and the ``actions`` column is by far
#: the largest field, so we deliberately keep chunks small to bound peak RSS.
CHUNK_SIZE = 200_000

#: Number of student buckets. Rows are routed by ``user_id % N_BUCKETS`` so that
#: every row belonging to a student lands in exactly one bucket. Each bucket is
#: then small enough to sort in memory, which yields a globally
#: student-contiguous, time-ordered dataset without ever sorting 10M rows at once.
N_BUCKETS = 32

#: Parquet compression. zstd gives noticeably smaller files than snappy at
#: comparable read speed for this mostly-numeric schema.
PARQUET_COMPRESSION = "zstd"

#: Target rows per Parquet row-group: large enough for efficient scans, small
#: enough that column chunks stay individually loadable.
ROW_GROUP_SIZE = 256_000


# --------------------------------------------------------------------------
# Column naming
# --------------------------------------------------------------------------

#: The affect detector columns in the raw file carry unwieldy names; we expose
#: short, analysis-friendly aliases throughout the app.
AFFECT_RENAME = {
    "Average_confidence(BORED)": "boredom",
    "Average_confidence(FRUSTRATED)": "frustration",
    "Average_confidence(CONFUSED)": "confusion",
    "Average_confidence(CONCENTRATING)": "concentration",
}

#: Canonical order of the four affective states.
AFFECT_COLS = ["boredom", "frustration", "confusion", "concentration"]

#: Human-readable labels (the raw CONCENTRATING detector predicts the construct
#: the literature calls "engaged concentration").
AFFECT_LABELS = {
    "boredom": "Boredom",
    "frustration": "Frustration",
    "confusion": "Confusion",
    "concentration": "Engaged Concentration",
}

#: Integer codes used to store the dominant affective state compactly.
AFFECT_CODES = {name: i for i, name in enumerate(AFFECT_COLS)}

#: Performance / cognitive columns used opposite the affect columns.
PERFORMANCE_COLS = [
    "correct",
    "hint_count",
    "attempt_count",
    "ms_first_response",
    "overlap_time",
    "bottom_hint",
]

#: Friendly labels for performance metrics.
PERFORMANCE_LABELS = {
    "correct": "Correct (partial credit)",
    "correct_binary": "Correct on first attempt",
    "hint_count": "Hints requested",
    "attempt_count": "Attempts",
    "ms_first_response": "First response time (ms)",
    "overlap_time": "Time on problem (ms)",
    "bottom_hint": "Reached bottom-out hint",
    "solved_eventually": "Solved eventually",
    "off_task_s": "Estimated off-task time (s)",
    "n_fast_answers": "Rapid successive answers",
    "n_rapid_hints": "Rapid successive hints",
}

#: Columns offered as grouping dimensions in the sidebar / charts.
DIMENSION_LABELS = {
    "skill": "Skill",
    "school_id": "School",
    "teacher_id": "Teacher",
    "user_id": "Student",
    "problem_type": "Problem type",
    "tutor_mode": "Tutor mode",
    "type": "Problem-set type",
    "student_class_id": "Class",
}


# --------------------------------------------------------------------------
# Behavioural heuristics (documented so results stay interpretable)
# --------------------------------------------------------------------------

#: A pause between two consecutive in-problem actions longer than this is
#: treated as the student having disengaged from the task. 180 s is a
#: conservative choice: it comfortably exceeds normal think-time for middle
#: school maths items.
OFF_TASK_MIN_GAP_MS = 180_000

#: Pauses longer than this are *not* counted as off-task: at that point the
#: student has almost certainly left the session entirely (problems are
#: frequently left open overnight), so they are recorded separately as
#: session abandonment rather than inflating off-task estimates.
OFF_TASK_MAX_GAP_MS = 3_600_000

#: Two consecutive answer attempts closer together than this suggest
#: guess-and-check rather than reasoning ("gaming the system").
FAST_ANSWER_GAP_MS = 5_000

#: Two consecutive hint requests closer together than this suggest the student
#: is clicking through hints to reach the answer rather than reading them.
RAPID_HINT_GAP_MS = 3_000

#: Gap between the end of one problem and the start of the next, above which
#: the two problems are considered to belong to different working sessions.
#: Affective transitions are not carried across a session boundary.
SESSION_BREAK_S = 1_800

#: Value stored for a missing identifier. Identifier columns are kept integral
#: (4x smaller than float + NaN), so absent IDs need a sentinel rather than NaN.
#: It must be excluded from distinct counts and from filter option lists, or a
#: handful of records with no school recorded would show up as a real school.
MISSING_ID = -1

#: ``ms_first_response`` is capped in the source data at this value.
MS_RESPONSE_CAP = 10_080_000


# --------------------------------------------------------------------------
# Explanatory copy (single source of truth for UI tooltips)
# --------------------------------------------------------------------------

#: Per-metric help text. Every entry states the value RANGE and what a HIGH
#: value means, because neither is self-evident from a column header. Surfaced
#: as column tooltips and chart captions so the same wording appears everywhere.
METRIC_HELP = {
    # --- affect detectors -------------------------------------------------
    "boredom": "Detector confidence that the student was bored. Range 0-1; "
               "higher = more bored. A model prediction, not an observation.",
    "frustration": "Detector confidence that the student was frustrated. "
                   "Range 0-1; higher = more frustrated. A model prediction.",
    "confusion": "Detector confidence that the student was confused. "
                 "Range 0-1; higher = more confused. A model prediction.",
    "concentration": "Detector confidence for engaged concentration. "
                     "Range 0-1; higher = more focused. A model prediction.",
    # --- performance ------------------------------------------------------
    "correct": "Score with partial credit. Range 0-1; 1 = solved on the first "
               "attempt, values below 1 = partial credit after hints/attempts.",
    "correct_binary": "Solved on the first attempt. 0 or 1; 1 = correct first "
                      "try. Any hint use forces this to 0 by definition.",
    "solved_eventually": "Ever answered correctly on this problem. 0 or 1; "
                         "1 = solved at some point, however many attempts.",
    "hint_count": "Number of hints requested. 0 or more; higher = more help "
                  "needed.",
    "bottom_hint": "Reached the final hint, which reveals the answer. 0 or 1; "
                   "1 = the answer was shown.",
    "attempt_count": "Number of answer attempts. 1 or more; higher = more "
                     "retries before resolving the problem.",
    "ms_first_response": "Milliseconds until the first action. Higher = longer "
                         "before responding. Capped at 10,080,000 ms in source.",
    "overlap_time": "Milliseconds spent on the problem. Higher = longer.",
    # --- mined behavioural features --------------------------------------
    "off_task_s": f"Estimated off-task seconds: pauses of "
                  f"{OFF_TASK_MIN_GAP_MS // 1000}-{OFF_TASK_MAX_GAP_MS // 1000} s "
                  "while the problem was open. Higher = more disengagement.",
    "abandoned_gap_s": "Longest pause over 1 hour, treated as leaving the "
                       "session rather than idling. Higher = longer absence.",
    "max_action_gap_s": "Longest pause between two actions, in seconds.",
    "action_span_s": "Seconds from the first to the last action.",
    "n_fast_answers": "Answer pairs submitted under 5 s apart - the "
                      "guess-and-check signature. Higher = more gaming.",
    "n_rapid_hints": "Hint pairs requested under 3 s apart - hints clicked "
                     "through rather than read. Higher = more hint abuse.",
    "n_actions": "Total actions recorded on this problem.",
    "n_correct_answers": "Answer actions marked correct by the tutor.",
    "n_wrong_answers": "Answer actions marked incorrect by the tutor.",
    # --- longitudinal ------------------------------------------------------
    "seq_index": "Position of this problem in the student's year, from 0.",
    "gap_prev_s": "Idle seconds since the previous problem ended; -1 = first.",
    "prior_correct_rate": "The student's first-attempt success rate before "
                          "this problem. Range 0-1; excludes the current row.",
    "new_session": "1 = more than 30 minutes since the previous problem, so "
                   "this starts a new working session.",
    # --- NCDM outputs ------------------------------------------------------
    "theta": "Estimated proficiency for this skill. Range 0-1; higher = "
             "stronger mastery. N/A = the student never attempted the skill, "
             "so no estimate exists.",
    "q_learned": "Learned requirement strength: how much this item depends on "
                 "this skill. Range 0-1; higher = the skill matters more. "
                 "Continuous and never thresholded. CAUTION: read these values "
                 "comparatively, not absolutely. Cells on untagged skills start "
                 "at q_init_low = 0.10 and drift upward during training, so a "
                 "value above 0.5 is NOT evidence that the skill is required - "
                 "raising the initialiser inflates the share above 0.5 from 30% "
                 "to 85% while measured recovery quality actually falls.",
    "k_difficulty": "Difficulty of this item on this skill. Range 0-1; higher "
                    "= harder, i.e. more proficiency needed to succeed.",
    "risk_index": "Composite disengagement risk, rescaled to 0-100 within the "
                  "filtered cohort. Higher = more at risk. Relative, not "
                  "absolute - it is a screening signal, not a diagnosis.",
}

#: Colour semantics, rendered as visible legends rather than left implicit.
COLOR_LEGENDS = {
    "affect": [
        ("#5C6BC0", "Boredom", "disengaged, under-stimulated"),
        ("#E53935", "Frustration", "stuck and agitated"),
        ("#FB8C00", "Confusion", "uncertain, actively struggling"),
        ("#43A047", "Engaged concentration", "productive focus"),
    ],
    "qmatrix": [
        ("#E53935", "Red outline", "skill tagged in the original dataset"),
        ("#12395F", "Dark blue fill", "high learned requirement (near 1)"),
        ("#CFE3F7", "Pale blue fill", "low learned requirement (near 0)"),
    ],
    "correlation": [
        ("#0D47A1", "Blue", "positive correlation, up to r = +1"),
        ("#F5F7FA", "Neutral", "no linear association, r = 0"),
        ("#B71C1C", "Red", "negative correlation, down to r = -1"),
    ],
    "ability": [
        ("#1A9850", "Green", "high proficiency, near 1"),
        ("#FFFFBF", "Yellow", "mid proficiency, near 0.5"),
        ("#D73027", "Red", "low proficiency, near 0"),
    ],
}


# --------------------------------------------------------------------------
# Presentation
# --------------------------------------------------------------------------

#: Intuitive colour language for the affective states: green = productive
#: engagement, red = frustration, amber = confusion, indigo = boredom.
AFFECT_COLORS = {
    "boredom": "#5C6BC0",
    "frustration": "#E53935",
    "confusion": "#FB8C00",
    "concentration": "#43A047",
}

#: Material-inspired accent palette used for non-affective series.
MATERIAL_PALETTE = [
    "#1E88E5", "#8E24AA", "#00897B", "#F4511E",
    "#3949AB", "#C2185B", "#00ACC1", "#6D4C41",
]

#: Above this many rows, distribution-style charts (violin/box/scatter) draw a
#: deterministic random sample instead of every point. Always surfaced in the UI.
CHART_SAMPLE_THRESHOLD = 300_000

#: Seed for every sampling operation, so figures are reproducible.
RANDOM_SEED = 20122013

#: Page-size choices in the Data Explorer.
PAGE_SIZES = [20, 50, 100, 250]
