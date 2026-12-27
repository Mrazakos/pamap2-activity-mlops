# Experiment plan and reasoning

Written **before** any model was trained. Each round changes one group of settings, keeps
everything else fixed, and selects on **validation macro-F1** only. The test subjects are
evaluated once, for the final models. Results and the decisions actually taken are added under
each round as the runs finish (numbers copied from MLflow, run ids linked).

Fixed for all rounds unless stated: `data-v2`, window 5.12 s with 50 % overlap, `all` sensors,
seed 42, AdamW, early stopping on val macro-F1 (patience 8, max 40 epochs), GPU type `rtx2080ti`.

## Baseline

* **Hypothesis.** Hand-crafted statistical and spectral features with a RandomForest already
  separate most activities; this is the bar the CNN has to beat.
* **Runs.** RandomForest `n_estimators ∈ {100, 300, 500}` × `max_depth ∈ {None, 20}` (cheap, CPU),
  plus LogisticRegression as a sanity check (a linear model on the same features).
* **Status.** Slurm job array 10587 (2026-11-24), MLflow parent run
  `edc65d1187…` on the university server. The sweep file holds four of the six grid points
  (`max_depth=20` only with 300 trees) plus LogisticRegression.
* **Observed.** RandomForest val macro-F1 0.920 (100 trees, run `086a3e93`), 0.921 (300, `81d85a59`),
  0.924 (500, `9de24338`); `max_depth=20` gives exactly the 300-tree result (`58af608b`), so trees
  never reach depth 20 and the depth limit is inactive. Train macro-F1 is 0.9997 for every forest.
  LogisticRegression reaches 0.833 (`6e97e688`) and fails mainly on *descending stairs* (F1 0.21):
  the activities the forest separates with non-linear feature combinations. Every forest gets
  *standing* right (F1 0.92); its weakest class is *vacuum cleaning* (0.82–0.83).
* **Decision.** 500 trees by the selection rule (val macro-F1). The margin over 300 trees is
  0.004; Round D measures whether that is more than seed noise.

## Round A: learning rate (1D CNN)

* **Hypothesis.** LR is the most sensitive optimiser setting; too high diverges or oscillates,
  too low under-fits within 40 epochs.
* **Runs.** `train.lr ∈ {1e-2, 1e-3, 3e-4, 1e-4}`, everything else fixed.
* **Next.** The best LR is fixed for all later rounds.
* **Status.** First run 2026-11-23 on the interim SQLite store (job array 10466). Re-run on the
  university MLflow server 2026-11-24 as job array 10590, parent run `95509c8ed3…`: runs
  `3711546c` (1e-2), `85529502` (1e-3), `859cddee` (3e-4), `9fc8fdb3` (1e-4). The server re-run
  reproduced the interim numbers exactly.
* **Observed.** Best val macro-F1 0.795–0.827 for all four LRs, far below the
  RandomForest (0.921). Train macro-F1 ≈ 0.99 from epoch 2, validation loss rises from the start
  and val macro-F1 swings ±0.05 between epochs, so the LR differences are within noise.
  `lr=1e-2` peaks at epoch 3 and ends at 0.64 (oscillation). Three of four LRs predict almost no
  *standing* window correctly: 94 % are classified as *vacuum cleaning* (validation subject 102).
* **Decision.** `lr=3e-4`: best of the stable settings (`1e-2` wins on paper only through one
  early peak).

## Round S: solutions to the Round A failure modes

Pulls the Round B capacity/regularisation runs and the CNN-GRU forward, because Round A showed
that the CNN fails by over-fitting the training subjects, not through its optimiser settings.

* **Reference.** CNN, `lr=3e-4`, everything else as fixed above.
* **Candidate fixes, one change each.**
  * `model.name=cnn_gru`: temporal order of movement phases (stairs, vacuuming strokes).
  * `model.dropout=0.5`, `model.conv_channels=[32,64,64]`, `train.weight_decay=1e-3`: less
    capacity to memorise 7 training subjects.
  * `train.scheduler=cosine`: smaller late steps, against the epoch-to-epoch oscillation.
  * `windows.window_seconds=2.56`: twice as many training windows, less context.
* **Hypothesis.** Regularisation narrows the train/val gap; the standing/vacuum confusion is a
  posture/orientation difference of the validation subject that capacity changes alone will not
  fix, so the RandomForest stays ahead unless the CNN-GRU or shorter windows recover *standing*.
* **Selection.** Validation macro-F1, plus *standing* F1 and the final-vs-best gap as stability
  checks. The winner becomes the reference for Round C.
* **Also on the server:** the planned baseline sweep (`configs/sweeps/baseline.txt`).
* **Status.** 2026-11-24, job arrays 10593/10595/10597/10599 (submitted in parts because of the
  QOS submit limit), parent run `c35ecc78f1…`.
* **Observed.**

  | Change | Run | best val macro-F1 | final | best epoch | *standing* F1 |
  |---|---|---|---|---|---|
  | reference (CNN, lr 3e-4) | `9275f519` | 0.812 | 0.774 | 20 | 0.06 |
  | `model.name=cnn_gru` | `66f8ca86` | 0.816 | 0.805 | 1 | 0.79 |
  | `model.dropout=0.5` | `b9d1edcc` | 0.805 | 0.788 | 11 | 0.00 |
  | `conv_channels=[32,64,64]` | `d5894db6` | 0.790 | 0.749 | 1 | 0.53 |
  | `weight_decay=1e-3` | `2cbe4a42` | 0.813 | 0.775 | 20 | 0.06 |
  | `scheduler=cosine` | `154e215f` | 0.793 | 0.681 | 7 | 0.00 |
  | `window_seconds=2.56` | `67e6a7af` | 0.777 | 0.701 | 8 | 0.05 |

  The reference run is bit-identical to its Round A twin `859cddee` (same metrics, same best
  epoch) although it ran in another job array: the training is deterministic across jobs.
  No change closes the gap to the RandomForest (0.924). Regularisation (dropout, weight decay,
  cosine) leaves *standing* at 0, as hypothesised. The only stable model that recognises
  *standing* is the CNN-GRU. It peaks at epoch 1 but, unlike `lr=1e-2` in Round A, stays there
  (final 0.805, the smallest best-to-final gap of all deep runs). The smaller CNN also recovers
  some *standing* at epoch 1 but then degrades. Pattern across Rounds A and S: every model that
  gets *standing* right does so in the first epochs. Longer training memorises the seven
  training subjects' posture, which validation subject 102 does not share.
* **Decision.** The CNN-GRU (`lr=3e-4`) becomes the deep reference: it wins on all three
  selection criteria. Its 0.004 lead in macro-F1 is small; Round D tests whether it and the
  *standing* recovery survive other seeds. The RandomForest remains the best model overall.

## Round B: status

Superseded by Round S, which ran its window-length and capacity/regularisation questions as
single changes against the reference. Only class weighting is left; it runs with Round C on the
deep model chosen in Round D (the CNN, `lr=3e-4`), with four seeds: `train.class_weighting=false`.
These runs were not made in the end.

## Round D: seed noise floor (added 2026-12-10, before its runs)

* **Why.** Rounds A and S compare single runs whose differences are often below 0.01, and the
  Round S decision rests on a 0.004 margin. Without the seed-to-seed spread there is no way to
  tell a real improvement from noise.
* **Runs.** Seeds 1, 2, 3 (seed 42 exists) for the CNN reference (`lr=3e-4`), the CNN-GRU
  (`lr=3e-4`) and the 500-tree RandomForest: nine runs.
* **Hypothesis.** The CNN's val macro-F1 spreads by ≥ 0.01 across seeds, so most Round A/S
  differences are noise; the RandomForest spreads by < 0.005. The CNN-GRU's *standing* recovery
  is real if *standing* F1 > 0.5 in at least two of its three new seeds.
* **Selection.** Mean val macro-F1 over the four seeds decides the deep model for the final
  round (CNN-GRU vs CNN) and the forest size (500 vs 300 trees, if 500 is not ahead by more than
  the forest's own seed spread the cheaper 300 trees stay).
* **Observed, deep** (job array 11893 on `rtx2080`, parent `e1b6c90b…`):

  | Seed | CNN | best ep | *standing* | CNN-GRU | best ep | *standing* |
  |---|---|---|---|---|---|---|
  | 42 | 0.810 (`c1073bc6`) | 20 | 0.06 | 0.816 (`72d7b904`) | 1 | 0.79 |
  | 1 | 0.767 (`67ed373f`) | 8 | 0.12 | 0.790 (`b803a899`) | 10 | 0.15 |
  | 2 | 0.867 (`20c24306`) | 0 | 0.89 | 0.849 (`90327f0d`) | 8 | 0.83 |
  | 3 | 0.778 (`81e25c59`) | 1 | 0.17 | 0.738 (`061fa61e`) | 8 | 0.88 |
  | **mean** | **0.805** | | | **0.798** | | |

  The seed spread is about 0.10 for both models, ten times the hypothesised floor: every
  difference between single deep runs in Rounds A and S (at most 0.05) is within seed noise, so
  those rounds could not have ranked their settings. The CNN-GRU passes its *standing* test
  (F1 > 0.5 in two of three new seeds), but the CNN also recovers *standing* with seed 2, so
  this is not specific to the recurrent layer: whether a run learns subject 102's standing
  posture depends on the seed. The seed-42 CNN on `rtx2080` (0.810) differs from the same
  config on `rtx2080ti` (0.812), as expected across GPU types.
* **Decision, deep.** By the rule above (mean over four seeds) the **CNN with `lr=3e-4`** is the
  final deep model (0.805 vs 0.798; the margin is itself within noise, but the rule was fixed
  before the runs). The seed stays 42, as fixed for all rounds: picking the best seed on
  validation would be selection on noise. Consequence for the remaining rounds: a single deep
  run cannot be compared with another, so every deep configuration in Round C, the data round
  and Round B runs with the same four seeds and is compared by its mean.
* **GPU type.** The deep part was first submitted on `rtx2080ti` (job array 11883, parent
  `9a95e147…`) and cancelled before any task started: those nodes were booked by other jobs for
  about 15 h. It runs on `rtx2080` instead (`configs/sweeps/round_d_seeds_rtx2080.txt`), with
  seed 42 re-run there too, so the four seeds of each model come from one GPU type. Round C, the
  data round and the final model use the same GPU type (see [Reproducibility](reproducibility.md)).
* **Observed, forest** (job array 11884, parent `b6d76527…`). 500 trees, val macro-F1 by seed:
  0.924 (42), 0.932 (1, `68dad49d`), 0.928 (2, `2595c37e`), 0.929 (3, `d2df703b`); mean 0.928,
  range 0.008. The forest is less seed-stable than hypothesised (0.008, not < 0.005), but every
  seed stays far above every deep run so far. *Standing* F1 is 0.91–0.93 for all seeds.
* **Decision, forest.** 500 trees led 300 trees by 0.004 at seed 42, half the forest's own seed
  range, so by the rule above the default 300-tree forest stays the final baseline (no change
  to `configs/params.yaml`, the DVC `baseline` stage is already that model).

## Round B: window length, then capacity and regularisation

* **Hypothesis 1.** 5.12 s contains several gait cycles; 2.56 s gives twice as many windows and a
  quicker response but less context. Runs: `windows.window_seconds ∈ {2.56, 5.12}`.
* **Hypothesis 2.** With only 7 training subjects, the model over-fits subject idiosyncrasies;
  more dropout or fewer channels may help, and class weighting helps the rare classes.
  Runs: `model.dropout ∈ {0.3, 0.5}`, `model.conv_channels ∈ {[64,128,128], [32,64,64]}`,
  `train.class_weighting ∈ {true, false}` (chosen one at a time from the best so far).

## Round C: the smartwatch question

* **Hypothesis.** A wrist-only device loses most on posture (sitting/standing) and stairs, which
  the ankle and chest sensors capture; heart rate partly compensates for intensity.
* **Runs.** Best config with `data.sensor_subset ∈ {all, wrist_hr, wrist}` (+ `chest_hr` if budget allows).
* **Runs as submitted (2026-12-10).** `wrist_hr`, `wrist`, `chest_hr` for the final 300-tree
  RandomForest (the overall best model; `all` exists). After Round D, the deep part runs on the
  final CNN (`lr=3e-4`) with seeds 42, 1, 2, 3 per subset (`configs/sweeps/round_c_deep.txt`,
  `rtx2080`), compared with the Round D CNN mean for `all` (0.805). The forest computes its features in memory for each subset (run tag
  `features.source=in_memory`).
* **Observed, forest** (job array 11887, parent `4a4c82fa…`; same 5,425 / 999 train/val windows
  for every subset):

  | Sensors | Run | features | val macro-F1 | *standing* | *sitting* | stairs up / down | *vacuum* |
  |---|---|---|---|---|---|---|---|
  | all (reference) | `81d85a59` | 515 | 0.921 | 0.92 | 0.92 | 0.92 / 0.89 | 0.83 |
  | `wrist_hr` | `8971dc0b` | 179 | 0.920 | 0.89 | 0.89 | 0.79 / 0.79 | 0.92 |
  | `wrist` | `d8d1e65e` | 168 | 0.886 | 0.91 | 0.88 | 0.77 / 0.77 | 0.83 |
  | `chest_hr` | `740efc33` | 179 | 0.519 | 0.22 | 0.63 | 0.37 / 0.03 | 0.82 |

  The hypothesis holds for stairs (wrist-only loses 0.12–0.15 F1 on each direction) but not for
  posture: the wrist alone still separates sitting and standing for this validation subject.
  Heart rate is worth 0.034 macro-F1 on top of the wrist and almost closes the gap to all
  three IMUs (0.920 vs 0.921), mostly by fixing *vacuum cleaning*. The chest IMU with heart
  rate is far worse than the wrist alone: it cannot tell *descending stairs* (0.03) or
  *standing* (0.22) apart for subject 102. For the forest, a smartwatch with a heart-rate
  sensor is enough on this validation subject; the chest strap is not.
* **Observed, deep** (job array 11909 on `rtx2080`, parent `ece88d5e…`; 7 of the 20 planned runs
  were made, the rest was dropped):

  | Sensors | 42 | 1 | 2 | 3 | mean |
  |---|---|---|---|---|---|
  | all (Round D) | 0.810 | 0.767 | 0.867 | 0.778 | 0.805 |
  | `wrist_hr` | 0.956 (`d0d4db98`) | 0.963 (`12b9a66a`) | 0.958 (`aea02274`) | 0.952 (`6a05e537`) | 0.957 |
  | `wrist` | 0.905 (`67cd569e`) | 0.925 (`bf4a285f`) | 0.920 (`5c114209`) | not run | 0.917 |

  The hypothesis is wrong for the CNN: removing the chest and ankle sensors helps, by far more than
  the seed spread, and *standing* is at least 0.91 in all seven runs. With `wrist_hr` the CNN is
  above the forest on this validation subject. A likely reason is that the extra channels
  carry posture and placement differences between subjects that the CNN memorises.
* **Decision.** None for the final models: they were fixed on 2026-12-10 before these runs, and the
  result rests on one validation subject. Testing it with LOSO is the first follow-up.

## Additional model: CNN-GRU

* **Hypothesis.** A recurrent layer over the CNN feature sequence models the order of movement
  phases (e.g. stairs up vs down) better than global average pooling.
* **Runs.** `model.name=cnn_gru` with the best Round A/B settings, compared with the CNN.
* **Status.** Answered in Round S (CNN-GRU became the deep reference) and Round D (seeds).

## Data round: data-v1 vs data-v2

* **Hypothesis.** Naive cleaning (interpolating across long gaps, windows across activity
  boundaries with majority labels, saturating ±6 g channels and invalid orientation kept) hurts
  generalisation; the full pipeline should score higher on validation.
* **Runs.** The best config on `data.version=v1` and `v2` (v1 is fetched from its DVC tag).
* **Runs as submitted (2026-12-10).** `data.version=v1` for the final 300-tree RandomForest
  and, after Round D, the final CNN with seeds 42, 1, 2, 3; their v2 runs exist. Both read v1 through `src/data_versions.py`
  (`data/versions/v1/clean`, identical to tag `data-v1`), never the v2 workspace.
* **Observed, forest** (same job array 11887): v1 run `35425b6c` reaches val macro-F1 0.830,
  against 0.921 on v2 (`81d85a59`), although v1 keeps more channels (938 features vs 515:
  orientation, ±6 g accelerometer, temperature) and slightly more windows (5,573 / 1,027). The
  loss is concentrated in *sitting* (0.31 vs 0.92) and *standing* (0.78 vs 0.92). Hypothesis
  confirmed: the full quality pipeline is worth 0.09 macro-F1 to the forest.
* **Deep part:** not run.

## Final

* Best configuration promoted into `configs/params.yaml`, produced with `dvc repro`, evaluated
  once on the test subjects, then `verify-repro` for the final model and the baseline, and LOSO
  for both.
* **Final models (decided 2026-12-10, before any of the steps below).** Baseline: RandomForest,
  300 trees (the default, Round D). Deep: CNN, `lr=3e-4`, seed 42, otherwise the defaults
  (Round D). The only change to `configs/params.yaml` is `train.lr: 0.0003`.
* **Steps.** (1) `dvc repro` on `rtx2080`: re-runs `features` and `baseline` (their code
  changed on this branch, so this also shows the outputs are unchanged), trains the CNN and
  evaluates both models on test subject 101, once. (2) `verify-repro` for both new runs, at the
  same commit and GPU type. (3) LOSO for the CNN (the forest's LOSO is job 11892).
  The LOSO fold that holds out 101 and validates on 102 is the official split, so it repeats the
  test evaluation; LOSO is submitted only after the final models are fixed, so it cannot
  influence the choice.
* **Outcome.** Test macro-F1 0.747 (forest, `d2fb3901`) and 0.557 (CNN, `0daa3b44`); LOSO
  0.930 ± 0.071 (`245f81fd`) and 0.835 ± 0.190 (`8ec85f84`). `verify-repro` passed for the CNN; for the
  forest it reported the missing test metrics described in [Reproducibility](reproducibility.md).
  The forest is the better model.
