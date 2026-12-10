# Weaknesses and open issues

This page is completed from the final results; the items below are known *a priori* and are
quantified with MLflow numbers once the runs exist.

* **Nine subjects, little diversity.** One person in test means a single subject's habits can
  swing the test score; LOSO quantifies this spread.
* **Lab protocol, not free living.** Activities were performed in a fixed order and setting.
* **Determinism is tied to one GPU type** (`rtx2080ti`) and one software stack.
* **Tracking server reachable only from the cluster network.** Since 2026-11-24 every run is
  tracked on the university MLflow server (`.env`); the earlier SQLite store on `/shared` remains
  as a fallback. Browsing the server from outside needs an SSH tunnel through `deep21`.
