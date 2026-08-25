# Replication package

**When Can a Q-Matrix Be Learned from Response Data? Gradient Masking and an
Observations-per-Cell Identifiability Criterion for Neural Cognitive Diagnosis**

Everything needed to reproduce every number, table and figure in the manuscript.
The response data are redistributed by their original providers rather than here;
this package contains the pipeline that reconstructs the analytic sample from the
public source file, the synthetic generator that needs no external data at all,
and the stored artefacts of every run that the manuscript reports.

## What is here

| Path | Contents |
|---|---|
| `code/NCDM.py` | the relaxed-Q model, the training loop and the recovery scoring |
| `code/experiments/identifiability.py` | the synthetic sweep over the observations-per-cell ratio, and the initialiser sensitivity grid |
| `code/experiments/masking_probe.py` | the probe of Table 3: does an implementation admit gradient to untagged cells? |
| `code/experiments/gradient_probe.py` | the float64 gradient measurement on the relaxed parameterisation |
| `code/experiments/baselines.py` | the matched-budget comparison against the four published architectures |
| `code/experiments/seed_coverage.py` | seed variability for the headline configuration |
| `code/experiments/recovery_detail.py` | rank distributions at each training budget |
| `code/experiments/figures.py` | every figure, generated from `results/` |
| `code/assistments_dashboard/ingest.py` | streaming conversion of the source CSV to a typed columnar store |
| `results/*.json` | the stored output of each run; the manuscript's tables are read from these |
| `figures/*.pdf` | the figures as submitted |

## Reproducing without the response data

The calibration study in the manuscript is synthetic and self-contained. It
generates responses from a known Q-matrix, so it needs no download:

```bash
pip install -r code/requirements.txt
python -m experiments.identifiability --synthetic-only
```

This reproduces the density-criterion curve and the phase transition it locates.

## Reproducing the real-data arm

1. Obtain the public release of the ASSISTments 2012–2013 school-year data with
   affect predictions from its distributors, under their terms.
2. Place the CSV at `datasets/2012/2012-2013-data-with-predictions-4-final.csv`.
3. Run the ingestion, then the analyses:

```bash
python -m assistments_dashboard.ingest          # CSV -> typed columnar store
python -m experiments.masking_probe             # Table 3
python -m experiments.baselines                 # Table 6
python -m experiments.seed_coverage             # headline seed variability
python -m experiments.recovery_detail           # rank distributions
python -m experiments.figures                   # all figures from results/
```

The ingestion is streamed with explicit dtypes because the source file does not
fit in memory under default type inference. It asserts the converted row count
against a quote-aware line count of the source, so a silently truncated
conversion fails rather than producing a smaller corpus.

## Two things worth knowing before you run it

**The masking probe differentiates with respect to the pre-mask per-skill
vector**, not with respect to each architecture's own parameters. That makes it
architecture-agnostic and means it needs no modification of the vendor code.

**Run it in float64 with dropout disabled.** An earlier float32 probe reported
583 of 979 pairs masked; that figure was an underflow artefact, not a
measurement, and it was withdrawn. In float64 the count is 0 of 979.

## Environment

Python 3.10. `code/requirements.txt` pins the dependency ranges. On a machine
without an NVIDIA GPU, install the CPU build of PyTorch first, otherwise pip
pulls a multi-gigabyte CUDA wheel that is never used:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r code/requirements.txt
```

The reported results were produced on Linux with torch 1.12 and independently
refitted on Windows 10 with torch 2.13.0+cpu; the manuscript reports both, and
the small differences between them are stated rather than averaged away.

## Licence

Code: MIT (see `LICENSE`). The response data are not covered by this licence and
are not redistributed here.
