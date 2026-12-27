# Weaknesses and open issues

Numbers are copied from MLflow; the full tables are in [Results](results.md).

## Model

* **Sitting and standing fail on the test subject.** For subject 101 both models score below 0.1 F1
  on both activities (forest: 0.02 and 0.07, CNN: 0.02 and 0.00). The forest predicts *lying* (47 %)
  or *standing* (31 %) for sitting, and *ironing* (64 %) for standing. In the other LOSO folds the
  forest reaches at least 0.84 on both (109 did neither), so this is a problem with this person's
  posture or sensor placement, not with the classes in general.
* **The CNN overfits the training subjects.** Train macro-F1 is about 0.99 after a few epochs while
  validation moves between 0.66 and 0.81. Dropout, weight decay, a smaller network and a cosine
  schedule did not fix it (Round S).
* **The CNN confuses rope jumping with descending stairs** (84 % of the rope-jumping test windows).
  The behaviour test `test_dir_more_movement_raises_high_intensity_probability` **fails** for the
  final CNN for the same reason: strong synthetic shaking of a resting window is classified as
  *descending stairs* instead of raising the probability of the high-intensity activities. The test
  stays as it is, because it describes a real defect. It is skipped where `models/deep` is absent
  (CI, laptop) and fails where the model is present.
* **Deep results depend on the seed.** Four seeds of the same CNN spread by 0.10 validation
  macro-F1, so a single deep run says little about a setting.

## Evaluation

* **One validation and one test subject.** Model selection rests on subject 102 alone. LOSO shows
  how far a single subject can be off: 0.747 to 0.965 for the forest without the trivial fold.
* **LOSO contains two weak folds.** Subject 109 only performed rope jumping, so its fold scores a
  trivial 1.0, and the CNN fold that validates on 109 (held out: 108) has no useful early-stopping
  signal and scores 0.471. Without both folds the means are 0.92 (forest) and 0.86 (CNN), so the
  ranking does not change. The final configuration was chosen with subjects that LOSO holds out,
  so LOSO is not a fully independent estimate either.
* **Lab protocol, not free living.** Nine people performed the activities in a fixed order and
  setting.

## Unfinished

* **Round C is incomplete for the CNN.** 7 of 20 planned runs exist: wrist with heart rate (four
  seeds) and wrist (three). There are no CNN results for the chest sensor, `data-v1` or training
  without class weighting; the forest results cover the first two.
* **The best validation result is not the final model.** The CNN on wrist and heart rate averages
  0.957 on validation, above the final forest (0.921). It finished after the final models were fixed
  and was not evaluated on test or LOSO.

## Infrastructure

* **Determinism is tied to one GPU type** and one software stack. The same configuration gives
  0.812 on `rtx2080ti` and 0.810 on `rtx2080`.
* **`verify-repro` does not repeat the test evaluation of baselines.** It therefore reports the final
  forest as not reproduced, although everything it recomputed matches
  (see [Reproducibility](reproducibility.md#verification-of-the-final-models)).
* **CI cannot test the trained model**, because neither data nor models are in the repository.
* **Tracking server reachable only from the cluster network.** Browsing it from outside needs an SSH
  tunnel through `deep21`; the earlier SQLite store on `/shared` remains as a fallback.
