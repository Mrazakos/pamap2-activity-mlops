# Results

Every table on this page is generated from the MLflow tracking store with `make export-runs`
(`scripts/export_runs.py`); no number in them is typed in by hand. The reasoning behind each
round is in [Experiments](experiments.md), the open problems in [Weaknesses](weaknesses.md).

## Baseline against the final deep model

Both models were fixed on validation subject 102 before the test subject was evaluated
(`dvc repro`, job 11902).

<!-- final-table:start -->
| model | val macro-F1 | val acc | test macro-F1 | test acc | run_id |
|---|---|---|---|---|---|
| baseline-random_forest | 0.921 | 0.915 | 0.747 | 0.779 | d2fb3901 |
| cnn | 0.81 | 0.82 | 0.557 | 0.649 | 0daa3b44 |
<!-- final-table:end -->

**The RandomForest baseline is the better model on validation, on test and in
leave-one-subject-out.** With seven training subjects, hand-crafted features generalise better to a
new person than features the CNN learns: the CNN almost fits the training subjects perfectly after a
few epochs while its validation score stops improving. Both models drop from validation to test,
the CNN much more.

## Test F1 per activity

<!-- per-class-table:start -->
| activity | baseline-random_forest | cnn |
|---|---|---|
| lying | 0.754 | 0.833 |
| sitting | 0.022 | 0.022 |
| standing | 0.073 | 0.0 |
| walking | 0.957 | 0.365 |
| running | 0.951 | 0.969 |
| cycling | 0.931 | 0.957 |
| nordic_walking | 0.96 | 0.626 |
| ascending_stairs | 0.9 | 0.871 |
| descending_stairs | 0.9 | 0.453 |
| vacuum_cleaning | 0.862 | 0.708 |
| ironing | 0.701 | 0.767 |
| rope_jumping | 0.957 | 0.115 |
<!-- per-class-table:end -->

* Both models fail on *sitting* and *standing* of test subject 101 and do well on cycling, running,
  and ascending stairs.
* The CNN additionally loses *walking* (predicted as Nordic walking) and *rope jumping* (predicted
  as descending stairs), which the forest gets right.

## Leave-one-subject-out

Macro-F1 on the held-out subject, over the activities that subject performed. Each fold trains the
final configuration from scratch and validates on the next subject in order. Parent runs:
`245f81fd` (forest, job 11892) and `8ec85f84` (CNN, job 11908).

<!-- loso-table:start -->
| held out | baseline-random_forest | cnn |
|---|---|---|
| 101 | 0.747 | 0.557 |
| 102 | 0.94 | 0.812 |
| 103 | 0.943 | 0.945 |
| 104 | 0.956 | 0.934 |
| 105 | 0.939 | 0.916 |
| 106 | 0.946 | 0.907 |
| 107 | 0.965 | 0.97 |
| 108 | 0.934 | 0.471 |
| 109 | 1.0 | 1.0 |
| mean | 0.93 | 0.835 |
| std | 0.071 | 0.19 |
<!-- loso-table:end -->

* Test subject 101 is the forest's hardest subject, so the single test score is a pessimistic
  estimate for a new person.
* The fold for 109 is trivial: that subject only performed rope jumping.
* The CNN's worst fold (108) validated on subject 109. One activity gives early stopping no
  useful signal, and the kept weights are those of the first epoch.

## Averages over seeds

Validation macro-F1 of every configuration that ran with more than one seed. The spread between
seeds of a deep model is larger than most differences between single runs in Rounds A and S, so
deep configurations are compared by their mean.

<!-- seeds-table:start -->
| model | data | sensors | window s | lr | bs | dropout | channels | cls-w | wd | sched | trees | depth | seeds | mean | min | max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline-random_forest | v2 | all | 5.12 |  |  |  |  |  |  |  | 500 |  | 4 | 0.928 | 0.924 | 0.932 |
| cnn | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none |  |  | 4 | 0.805 | 0.767 | 0.867 |
| cnn_gru | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none |  |  | 4 | 0.798 | 0.738 | 0.849 |
| cnn | v2 | wrist_hr | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none |  |  | 4 | 0.957 | 0.952 | 0.963 |
| cnn | v2 | wrist | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none |  |  | 3 | 0.917 | 0.905 | 0.925 |
<!-- seeds-table:end -->

* **CNN against CNN-GRU:** the means are closer than the seed spread. The CNN was chosen by the rule
  fixed before the runs, not because the difference is reliable.
* **The smartwatch question:** the CNN scores much higher with the wrist sensor alone, and higher
  still with wrist and heart rate, than with all three sensors, and varies less between seeds. Fewer
  channels leave less subject-specific signal to memorise. For the forest, wrist and heart rate
  match all sensors (run `8971dc0b` against `81d85a59`).
* These wrist runs finished after the final models were fixed, and they rest on one validation
  subject. They are the first thing to test next, not a final result; the wrist-only CNN has three
  of its four planned seeds.

## Naive against full cleaning

The 300-tree forest on `data-v1` (run `35425b6c`) scores clearly below the same forest on `data-v2`
(`81d85a59`), mostly because of *sitting*; see both rows below and the data round in
[Experiments](experiments.md).

## All tracked runs

<!-- runs-table:start -->
| round | run | stage | model | seed | data | sensors | window s | lr | bs | dropout | channels | cls-w | wd | sched | trees | depth | val macro-F1 | val acc | val F1 standing | test macro-F1 | test acc | best ep | LOSO mean | LOSO std | run_id |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | baseline-rf_n100_dNone_w5.12_all_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 100 |  | 0.9198 | 0.9149 | 0.9189 |  |  |  |  |  | 086a3e93 |
| baseline | baseline-rf_n300_dNone_w5.12_all_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9208 | 0.9149 | 0.9198 |  |  |  |  |  | 81d85a59 |
| baseline | baseline-rf_n500_dNone_w5.12_all_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 500 |  | 0.9244 | 0.9209 | 0.9198 |  |  |  |  |  | 9de24338 |
| baseline | baseline-rf_n300_d20_w5.12_all_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 | 20 | 0.9208 | 0.9149 | 0.9198 |  |  |  |  |  | 58af608b |
| baseline | baseline-logreg_C1_w5.12_all_data-v2_s42 | baseline | baseline-logistic_regression | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.8332 | 0.8629 | 0.7485 |  |  |  |  |  | 6e97e688 |
| round_a_lr | cnn_lr0.01_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.01 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.8268 | 0.8218 | 0.9101 |  |  | 3.0 |  |  | 3711546c |
| round_a_lr | cnn_lr0.001_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.7991 | 0.8238 | 0.0 |  |  | 11.0 |  |  | 85529502 |
| round_a_lr | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.812 | 0.8208 | 0.06 |  |  | 20.0 |  |  | 859cddee |
| round_a_lr | cnn_lr0.0001_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.7947 | 0.8188 | 0.0 |  |  | 11.0 |  |  | 9fc8fdb3 |
| round_s_solutions | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.812 | 0.8208 | 0.06 |  |  | 20.0 |  |  | 9275f519 |
| round_s_solutions | cnn_gru_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn_gru | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.8161 | 0.8238 | 0.7879 |  |  | 1.0 |  |  | 66f8ca86 |
| round_s_solutions | cnn_lr0.0003_bs64_do0.5_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.5 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.8047 | 0.8298 | 0.0 |  |  | 11.0 |  |  | b9d1edcc |
| round_s_solutions | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [32, 64, 64] | True | 0.0001 | none | 300 |  | 0.7902 | 0.7928 | 0.5263 |  |  | 1.0 |  |  | d5894db6 |
| round_s_solutions | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.001 | none | 300 |  | 0.8131 | 0.8218 | 0.06 |  |  | 20.0 |  |  | 2cbe4a42 |
| round_s_solutions | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | cosine | 300 |  | 0.7929 | 0.8168 | 0.0 |  |  | 7.0 |  |  | 154e215f |
| round_s_solutions | cnn_lr0.0003_bs64_do0.3_w2.56_all_data-v2_s42 | train | cnn | 42 | v2 | all | 2.56 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.7771 | 0.8065 | 0.0483 |  |  | 8.0 |  |  | 67e6a7af |
| - | baseline-rf_n300_dNone_w5.12_all_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9208 | 0.9149 | 0.9198 |  |  |  |  |  | 25fb74aa |
| round_d_seeds_rf | baseline-rf_n500_dNone_w5.12_all_data-v2_s2 | baseline | baseline-random_forest | 2 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 500 |  | 0.928 | 0.9259 | 0.9247 |  |  |  |  |  | 2595c37e |
| round_d_seeds_rf | baseline-rf_n500_dNone_w5.12_all_data-v2_s1 | baseline | baseline-random_forest | 1 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 500 |  | 0.9322 | 0.9309 | 0.9247 |  |  |  |  |  | 68dad49d |
| round_d_seeds_rf | baseline-rf_n500_dNone_w5.12_all_data-v2_s3 | baseline | baseline-random_forest | 3 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 500 |  | 0.9293 | 0.9279 | 0.914 |  |  |  |  |  | d2df703b |
| round_c_sensors_rf | baseline-rf_n300_dNone_w5.12_wrist_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | wrist | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.886 | 0.8889 | 0.9055 |  |  |  |  |  | d8d1e65e |
| round_c_sensors_rf | baseline-rf_n300_dNone_w5.12_wrist_hr_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | wrist_hr | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.92 | 0.9259 | 0.8846 |  |  |  |  |  | 8971dc0b |
| round_c_sensors_rf | baseline-rf_n300_dNone_w5.12_chest_hr_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | chest_hr | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.5194 | 0.5435 | 0.2202 |  |  |  |  |  | 740efc33 |
| round_c_sensors_rf | baseline-rf_n300_dNone_w5.12_all_data-v1_s42 | baseline | baseline-random_forest | 42 | v1 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.8302 | 0.8413 | 0.7784 |  |  |  |  |  | 35425b6c |
| - | loso-baseline | loso | - | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  |  |  |  |  |  |  | 0.93 | 0.0714 | 245f81fd |
| loso-baseline | baseline-rf_n300_dNone_w5.12_all_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9208 | 0.9149 | 0.9198 | 0.7473 | 0.7787 |  |  |  | ba840e16 |
| loso-baseline | baseline-rf_n300_dNone_w5.12_all_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9559 | 0.9607 | 0.9272 | 0.94 | 0.9359 |  |  |  | 059254d6 |
| loso-baseline | baseline-rf_n300_dNone_w5.12_all_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9497 | 0.95 | 0.9495 | 0.9425 | 0.9471 |  |  |  | 4bd3a366 |
| loso-baseline | baseline-rf_n300_dNone_w5.12_all_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9478 | 0.9506 | 0.8639 | 0.9561 | 0.9591 |  |  |  | c55e8deb |
| loso-baseline | baseline-rf_n300_dNone_w5.12_all_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9319 | 0.939 | 0.795 | 0.9388 | 0.939 |  |  |  | 60944c18 |
| loso-baseline | baseline-rf_n300_dNone_w5.12_all_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9577 | 0.9626 | 0.9296 | 0.946 | 0.9516 |  |  |  | 734f72b9 |
| loso-baseline | baseline-rf_n300_dNone_w5.12_all_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9386 | 0.9497 | 0.8837 | 0.9654 | 0.9705 |  |  |  | 69aba65b |
| loso-baseline | baseline-rf_n300_dNone_w5.12_all_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 1.0 | 1.0 | 0.0 | 0.934 | 0.9406 |  |  |  | 7c6a588e |
| loso-baseline | baseline-rf_n300_dNone_w5.12_all_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | all | 5.12 | 0.001 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.7544 | 0.7819 | 0.1091 | 1.0 | 1.0 |  |  |  | 1befe846 |
| round_d_seeds_rtx2080 | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s1 | train | cnn | 1 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.7673 | 0.7958 | 0.1176 |  |  | 8.0 |  |  | 67ed373f |
| round_d_seeds_rtx2080 | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.8096 | 0.8198 | 0.06 |  |  | 20.0 |  |  | c1073bc6 |
| round_d_seeds_rtx2080 | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s2 | train | cnn | 2 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.8667 | 0.8889 | 0.8927 |  |  | 0.0 |  |  | 20c24306 |
| round_d_seeds_rtx2080 | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s3 | train | cnn | 3 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.7782 | 0.7948 | 0.1698 |  |  | 1.0 |  |  | 81e25c59 |
| round_d_seeds_rtx2080 | cnn_gru_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn_gru | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.816 | 0.8238 | 0.7879 |  |  | 1.0 |  |  | 72d7b904 |
| round_d_seeds_rtx2080 | cnn_gru_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s1 | train | cnn_gru | 1 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.79 | 0.8178 | 0.1495 |  |  | 10.0 |  |  | b803a899 |
| round_d_seeds_rtx2080 | cnn_gru_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s2 | train | cnn_gru | 2 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.8493 | 0.8869 | 0.8263 |  |  | 8.0 |  |  | 90327f0d |
| round_d_seeds_rtx2080 | cnn_gru_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s3 | train | cnn_gru | 3 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.7377 | 0.7768 | 0.8764 |  |  | 8.0 |  |  | 061fa61e |
| - | baseline-rf_n300_dNone_w5.12_all_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9208 | 0.9149 | 0.9198 | 0.7473 | 0.7787 |  |  |  | d2fb3901 |
| - | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.8096 | 0.8198 | 0.06 | 0.5572 | 0.6491 | 20.0 |  |  | 0daa3b44 |
| - | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.8096 | 0.8198 | 0.06 | 0.5572 | 0.6491 | 20.0 |  |  | 10eb5b65 |
| - | baseline-rf_n300_dNone_w5.12_all_data-v2_s42 | baseline | baseline-random_forest | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9208 | 0.9149 | 0.9198 |  |  |  |  |  | d9a697c3 |
| - | loso-cnn | loso | - | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  |  |  |  |  |  |  | 0.8348 | 0.1902 | 8ec85f84 |
| loso-cnn | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.8096 | 0.8198 | 0.06 | 0.5572 | 0.6491 | 20.0 |  |  | 5aa00c3f |
| round_c_deep | cnn_lr0.0003_bs64_do0.3_w5.12_wrist_hr_data-v2_s42 | train | cnn | 42 | v2 | wrist_hr | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9561 | 0.959 | 0.9314 |  |  | 15.0 |  |  | d0d4db98 |
| loso-cnn | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9573 | 0.9577 | 0.8805 | 0.8121 | 0.8188 | 16.0 |  |  | 2cdf4c56 |
| round_c_deep | cnn_lr0.0003_bs64_do0.3_w5.12_wrist_hr_data-v2_s1 | train | cnn | 1 | v2 | wrist_hr | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.963 | 0.967 | 0.9406 |  |  | 12.0 |  |  | 12b9a66a |
| loso-cnn | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9526 | 0.9534 | 0.9519 | 0.9452 | 0.9502 | 12.0 |  |  | 34128a45 |
| round_c_deep | cnn_lr0.0003_bs64_do0.3_w5.12_wrist_hr_data-v2_s2 | train | cnn | 2 | v2 | wrist_hr | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.958 | 0.961 | 0.9453 |  |  | 11.0 |  |  | aea02274 |
| loso-cnn | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9452 | 0.9458 | 0.8344 | 0.9341 | 0.9352 | 12.0 |  |  | 28574e36 |
| round_c_deep | cnn_lr0.0003_bs64_do0.3_w5.12_wrist_hr_data-v2_s3 | train | cnn | 3 | v2 | wrist_hr | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9521 | 0.954 | 0.9126 |  |  | 13.0 |  |  | 6a05e537 |
| loso-cnn | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9237 | 0.9285 | 0.773 | 0.9157 | 0.9177 | 7.0 |  |  | 56038555 |
| loso-cnn | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9675 | 0.9739 | 0.934 | 0.9075 | 0.9106 | 15.0 |  |  | fec4f27c |
| round_c_deep | cnn_lr0.0003_bs64_do0.3_w5.12_wrist_data-v2_s42 | train | cnn | 42 | v2 | wrist | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9053 | 0.9009 | 0.9268 |  |  | 4.0 |  |  | 67cd569e |
| round_c_deep | cnn_lr0.0003_bs64_do0.3_w5.12_wrist_data-v2_s1 | train | cnn | 1 | v2 | wrist | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.925 | 0.9209 | 0.9261 |  |  | 12.0 |  |  | bf4a285f |
| loso-cnn | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.4822 | 0.5211 | 0.9583 | 0.9703 | 0.9773 | 14.0 |  |  | bfd50c89 |
| round_c_deep | cnn_lr0.0003_bs64_do0.3_w5.12_wrist_data-v2_s2 | train | cnn | 2 | v2 | wrist | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.9199 | 0.9209 | 0.9154 |  |  | 21.0 |  |  | 5c114209 |
| loso-cnn | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 1.0 | 1.0 | 0.0 | 0.471 | 0.4869 | 0.0 |  |  | 656c33c8 |
| loso-cnn | cnn_lr0.0003_bs64_do0.3_w5.12_all_data-v2_s42 | train | cnn | 42 | v2 | all | 5.12 | 0.0003 | 64 | 0.3 | [64, 128, 128] | True | 0.0001 | none | 300 |  | 0.7087 | 0.7524 | 0.0 | 1.0 | 1.0 | 11.0 |  |  | 886dd49c |
<!-- runs-table:end -->
