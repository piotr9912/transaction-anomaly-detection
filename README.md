# Pulse | Transaction Anomaly Detection

A financial operations team has capacity to review about 5% of incoming payments. Which transactions should it inspect first, and how many unusual events might it miss? Pulse compares two scikit-learn models under the same validation workload constraint.

**[Polish quick start](START_PL.md)** · **[Downloadable dashboard source](pulse.html)** · [Frozen metrics](metrics.json)

## Try it in two minutes

Download the repository ZIP, extract it and open **pulse.html** in a browser. All test data, plots and explanations are embedded. No server, API key or installation is required to explore the snapshot.

1. Open a Random Forest alert. Inspect the signed TreeSHAP contributions and compare the amount to the account's prior mean.
2. Select **Missed** to investigate false negatives. Decrease the threshold and watch recall and workload change together. Export the filtered queue to CSV.
3. Reset to validation, then switch to Isolation Forest. Compare the operating points on the precision–recall chart. The frozen table below the queue stays unchanged.

## Reference experiment

Seed 42 generated 6,000 fictional EUR transactions for 24 accounts. The chronological test window contains 56 simulated anomalies in 1,200 events.

| Model | Alerts | Detected | False alarms | Missed | Precision | Recall | F1 | Average precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 42 | 34 | 8 | 22 | 81.0% | 60.7% | 0.694 | 0.733 |
| Isolation Forest | 58 | 32 | 26 | 24 | 55.2% | 57.1% | 0.561 | 0.624 |

Random Forest caught two more labelled events while sending 16 fewer cases to review on this sample. Its advantage depends on having labels that resemble future cases. The synthetic generator deliberately creates overlapping patterns involving amounts and routing. A real pilot would require adjudicated labels, a separate future evaluation window, monitoring of customer segments and a cost model for missed cases.

## Train and track

On Windows run **start_windows.bat**. On Linux or macOS use a Python 3.12 virtual environment.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pulse --seed 42 --open
python -m pulse --history
python -m unittest discover -v
```

Each training run writes output/pulse.html and output/metrics.json. MLflow's lightweight client logs two experiment runs to the local SQLite store output/experiments.db. The history command prints the most recent 20 completed runs. The SQLite database is excluded from Git. The root snapshot records IDs from its original training environment. A fresh run creates new IDs. Use --out with a different directory to preserve multiple reports. The project trains from synthetic data only.

## Evaluation design

- **Time ordering.** The first 3,600 rows train the models, the next 1,200 select thresholds and the final 1,200 evaluate them. Each account's prior mean, recent activity and seen payees update only after a transaction's features are computed. Earlier unlabelled observations in the test window may inform later ones.
- **Features.** Log amount, ratio to historical mean, prior-hour count, new payee, cross-border flag, outside-hours flag and manual routing. IDs, labels and synthetic scenario names are excluded from model inputs. A first observation has a neutral ratio of one.
- **Scores.** Random Forest uses positive-class scores. Isolation Forest uses negated score_samples, making larger values more unusual. Its fit is unsupervised. Threshold selection uses validation labels for both models. The two score scales differ.
- **Thresholds.** Maximize validation F1 among thresholds that flag at most 60 validation rows, respecting ties and preferring the higher cutoff on equal F1. The frozen cutoff can exceed the workload target on future data. Dashboard adjustments are exploratory. Tuning on test outcomes would invalidate an independent evaluation.
- **Explanations.** TreeSHAP contributions are verified against every Random Forest prediction. Isolation Forest shows raw feature values only. Neither model establishes fraud or authorizes account actions.

## Engineering checks

Tests cover historical feature isolation, label leakage, tied thresholds, metric counts, workload constraints, SHAP additivity, persistence and report generation. GitHub Actions is configured to run tests and upload freshly trained dashboards on Windows and Ubuntu.

AI-assisted learning project for a financial operations portfolio. The bundled snapshot was generated on Python 3.12. Dependencies are version-ranged. Minor numerical differences across environments are possible.
