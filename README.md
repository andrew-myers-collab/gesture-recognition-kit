# gesture-recognition-kit

[![ci](https://github.com/andrew-myers-collab/gesture-recognition-kit/actions/workflows/ci.yml/badge.svg)](https://github.com/andrew-myers-collab/gesture-recognition-kit/actions/workflows/ci.yml)

Small accelerometer activity classifiers are often built with heavy libraries and checked with one accuracy number, so nobody can see which classes get confused or whether the same person was in both the train and the test set. This kit cuts 3-axis accelerometer traces into fixed windows, computes 22 stated features, trains a k-nearest-neighbor model and a decision tree with the Python standard library only, and prints a confusion matrix report with per-class metrics. It is a teaching and prototyping kit. It is not fit for medical, fall-detection, or safety use.

## Quick start

Needs Python 3.12 or later. No install step, no dependencies.

```
python -m gesture_kit evaluate --traces samples/traces --model tree --test-subjects S05,S06
python -m gesture_kit evaluate --traces samples/traces --model knn  --test-subjects S05,S06
python -m gesture_kit check --traces samples/defects/traces
python -m unittest discover -s tests -t .
```

Other commands: `features --traces PATH [--out F.csv]`, `train --traces PATH --model knn|tree --out M.json [--train-subjects S01,S02]`, `predict --traces PATH --model-file M.json [--format text|csv|json]`. Common options: `--rate 50 --window 128 --hop 64 --purity 0.8`; tree and k-NN options: `--k 5 --max-depth 6 --min-leaf 2`.
Exit codes: 0 clean, 1 an error check fired, 2 usage or file error.

## Pipeline

trace CSV -> check -> window (sliding, overlap) -> 22 features -> z-score scale (train data only) -> k-NN or tree -> confusion matrix report.

Trace CSV columns: `trace,subject,t_s,ax,ay,az,label`. `t_s` in seconds, `ax/ay/az` in m/s^2 with gravity. The label set is fixed in `gesture_kit/labels.py` (decision: four classes, no more): `RUN`, `SHAKE`, `STILL`, `WALK`.

Windowing: window i covers samples `[i*hop, i*hop + window)`. A shorter tail is dropped (WIN002). The window label is the most common sample label (tie: sorted-first label). If its share is below `--purity`, the window is dropped (WIN001).

## Features

m = sqrt(ax^2 + ay^2 + az^2) per sample. N = window length. All std values are population std.

| Name | Formula | Unit |
|---|---|---|
| `ax_mean`, `ay_mean`, `az_mean`, `m_mean` | sum / N | m/s^2 |
| `ax_std`, `ay_std`, `az_std`, `m_std` | sqrt(sum((x-mean)^2) / N) | m/s^2 |
| `*_min`, `*_max` (same 4 channels) | smallest and largest value | m/s^2 |
| `sma` | sum(abs(ax)+abs(ay)+abs(az)) / N | m/s^2 |
| `m_energy` | sum((m - m_mean)^2) / N | (m/s^2)^2 |
| `m_mcr` | crossings of m_mean (zero counts as positive) / (N-1) | ratio |
| `m_domfreq` | k*rate/N, k = argmax of DFT power P[k], k = 1..N/2, lowest k on ties; 0 if all P < 1e-12 | Hz |
| `m_dompow` | P[k] * 2 / N^2 (0 when m_domfreq is 0) | (m/s^2)^2 |
| `corr_xz` | Pearson correlation of ax and az; 0 if either std is 0 | ratio |

Order in output: the 16 channel features (ax, ay, az, m; each mean, std, min, max), then `sma, m_energy, m_mcr, m_domfreq, m_dompow, corr_xz`.

## Classifier rules

- Scaling: `z = (x - mean_train) / std_train` per feature; std 0 becomes 1. The stats are saved in the model.
- k-NN: Euclidean distance on scaled features. Take the k nearest; equal distances go by training index. Vote by count. A tie goes to the label with the lowest sum of distances, then to the sorted-first label.
- Tree (after Breiman et al. 1984): Gini(S) = 1 - sum p_c^2. Thresholds are midpoints between sorted distinct values. Gain = Gini(S) - nL/n Gini(L) - nR/n Gini(R); left = `x <= thr`. Ties: lowest feature index, then lowest threshold. Stop when the node is pure, depth = `--max-depth`, n < 2 x `--min-leaf`, or best gain <= 1e-12. A split must also leave at least `--min-leaf` windows on each side (an addition to the stop list; the spec does not forbid it). Leaf label: majority, tie to sorted-first.

## Metrics

Labels = sorted union of true and predicted. CM[t][p] = count. accuracy = trace / n. precision = CM[c][c] / column sum. recall = CM[c][c] / row sum. F1 = 2PR / (P+R). A zero denominator prints `n/a`. Macro-F1 averages the defined F1 values only and the report prints how many were used. Kappa = (p_o - p_e) / (1 - p_e), with p_e = sum(row_c x col_c) / n^2; `n/a` when p_e = 1.

## Checks

| Code | Level | Meaning |
|---|---|---|
| TRC001 | error | `t_s` not strictly rising (row number printed) |
| TRC002 | warning | time step differs from 1/rate by more than 10% (count, largest gap) |
| TRC003 | error | empty, non-numeric, NaN, or infinite value |
| TRC004 | warning | abs value >= range-g x 9.80665 for 3 or more samples in a row on one axis |
| TRC005 | error | label not in the label set |
| TRC006 | error | one trace with more than one subject |
| WIN001 | info | windows dropped for purity |
| WIN002 | info | tail samples dropped |
| MDL001 | warning | class has fewer training windows than k (k-NN) or 2 x min-leaf (tree) |
| MDL002 | error | a subject is in both the train and test sets |
| MDL003 | error | model file kind or feature names do not match this version |

`evaluate` trains on all subjects not in `--test-subjects`. An optional `--train-subjects` overrides this; it exists so MDL002 can be shown. Rows with bad numbers or labels are reported and left out of the windows. `predict` uses the window settings stored in the model unless you pass them. The `evaluate --format csv` output has one row per class (metrics and one column per predicted label); the summary values are in text and JSON output. Info findings are summarized in one line in the evaluate text report; `check` lists them.

## Sample output

Real output of `python -m gesture_kit evaluate --traces samples/traces --model tree --test-subjects S05,S06`:

```
true\pred        RUN   SHAKE   STILL    WALK   total
RUN               52       0       0       0      52
SHAKE              0      44       0       0      44
STILL              0       0      44       0      44
WALK               0       0       0      52      52
total             52      44      44      52     192

RUN     prec 1.000  rec 1.000  f1 1.000  support 52
SHAKE   prec 1.000  rec 1.000  f1 1.000  support 44
STILL   prec 1.000  rec 1.000  f1 1.000  support 44
WALK    prec 1.000  rec 1.000  f1 1.000  support 52

accuracy 1.000  macro-F1 1.000  kappa 1.000  windows 192
macro-F1 averaged over 4 of 4 classes

findings
26 info note(s) (WIN001/WIN002); run the check command to list them
```

Real output of `python -m gesture_kit check --traces samples/defects/traces`:

```
TRC001 error DEFECT-T001: t_s not strictly rising at row 102 (1 time(s))
TRC002 warning DEFECT-T001: 2 time step(s) off nominal 0.0200 s; largest 0.040 s
TRC002 warning DEFECT-T002: 1 time step(s) off nominal 0.0200 s; largest 0.520 s
TRC003 error DEFECT-T003: 1 bad value(s); first at row 51 column ay
TRC004 warning DEFECT-T004: 1 saturated run(s) at |a| >= 16 g
TRC005 error DEFECT-T005: unknown label(s): 'JOG'
TRC006 error DEFECT-T006: more than one subject: S01, S02
WIN002 info DEFECT-T001: 8 tail sample(s) dropped
WIN002 info DEFECT-T002: 8 tail sample(s) dropped
WIN002 info DEFECT-T003: 7 tail sample(s) dropped
WIN002 info DEFECT-T004: 8 tail sample(s) dropped
WIN002 info DEFECT-T006: 8 tail sample(s) dropped
```

Both models score macro-F1 1.000 on S05 and S06 because the synthetic classes are cleanly separated. Do not read that as a real-world result. A test asserts macro-F1 >= 0.90 for both.

## Design notes

- Leave-subjects-out: windows from one person look alike, so a random window split inflates accuracy. The split is by subject, and MDL002 stops a subject from sitting on both sides.
- Population std everywhere (divide by N), so a window is described by its own samples, not an estimate of a larger set.
- Train-only scaling: the scale stats come from training windows and are stored in the model. Test data never changes them.
- Macro-F1 averages only the classes whose F1 is defined, and says how many that was.
- Numbers are stored unrounded (model JSON, JSON report, features CSV). Text and CSV reports round to 3 decimals at the last print step.
- Everything is standard library. `math.fsum` is used for sums so a constant window gives exact zero spread.

## Limits

- Fixed nominal 50 Hz rate by default; no resampling or filtering. TRC002 only warns.
- Four fixed labels. Accelerometer only (no gyroscope or magnetometer).
- The DFT is O(N^2) per window. It is fine for N = 128 and slow for long windows.
- No pruning, forests, SVM, neural networks, or hyperparameter search.
- Synthetic signals are cleaner than real ones. Real wear, sensor placement, and sampling jitter will lower scores.

## Data

All data is synthetic. `tools/gen_samples.py` (seed 113) writes 24 traces for subjects S01 to S06 plus one mixed WALK/RUN trace (`DEMO-T025`) and six traces with planted defects in `samples/defects/traces/`. A test regenerates them and compares text with `samples/`.

## References

- T. M. Cover and P. E. Hart, "Nearest neighbor pattern classification", IEEE Trans. Information Theory 13(1), 21-27, 1967, doi 10.1109/TIT.1967.1053964.
- L. Breiman, J. H. Friedman, R. A. Olshen, C. J. Stone, Classification and Regression Trees, Wadsworth, 1984.
- J. Cohen, "A coefficient of agreement for nominal scales", Educational and Psychological Measurement 20, 37-46, 1960, doi 10.1177/001316446002000104.
- D. Anguita et al., "A public domain dataset for human activity recognition using smartphones", ESANN 2013. Source of the 50 Hz rate and the 128 / 64 window defaults. No data from it is used.
- Standard acceleration of gravity g_n = 9.80665 m/s^2 (exact).

License: MIT.
