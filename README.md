# Predicting Machine Failures with SQL and Python

**Question:** Which operating conditions cause machine failures, and can we predict them early enough to schedule maintenance instead of suffering unplanned downtime?

**Why it matters:** Unplanned downtime is expensive in any industry that runs equipment: manufacturing, energy, logistics, mining and utilities. Knowing *what* drives failures lets a team act before a breakdown.

**Data:** AI4I 2020 Predictive Maintenance dataset (UCI), 10,000 machine runs with air and process temperature, rotational speed, torque, tool wear, product quality type and failure labels. About 3.4% of runs fail. The data is synthetic, built to mimic real milling-machine behaviour, so treat the results as a method demonstration rather than a plant study.

**Tools:** SQL (SQLite), Python (pandas, scikit-learn, matplotlib)

## Key findings
- **Tool wear is a cliff, not a slope.** Failure rate sits around 2-3% until tools pass 200 minutes, then jumps to 15%.
- **High torque is the strongest warning sign.** Runs above 60 Nm fail 42% of the time, against under 2% in the 30-49 Nm range.
- **Three failure modes explain most breakdowns:** heat dissipation (115 events), overstrain (98) and power (95).
- **Heat failures need two conditions together:** a small gap between process and air temperature (under 8.6 K) *and* low speed (under 1,380 rpm). Every run meeting both failed.
- **Power failures sit at the extremes.** All 95 happened when mechanical power (torque x angular speed) fell below 3.5 kW or rose above 9 kW.
- **Low-quality product runs fail most:** 3.9% for type L against 2.1% for type H.

## Model results (2,500 unseen runs)
| Model | PR-AUC | Precision | Recall |
|---|---|---|---|
| Logistic regression, raw sensors | 0.39 | 0.37 | 0.45 |
| Random forest, raw sensors | 0.78 | 0.83 | 0.68 |
| **Random forest + engineered features** | **0.87** | **0.96** | **0.80** |

The best model caught 68 of 85 failures with only 3 false alarms. The jump from 0.78 to 0.87 came from adding three process-engineering features: temperature difference, mechanical power and a wear-times-torque strain measure. Domain knowledge beat a fancier algorithm.

I used PR-AUC, precision and recall rather than accuracy because failures are rare: a model that always predicts "no failure" would be 96.6% accurate and useless.

## Recommendations
1. Replace tools at about 200 minutes of wear instead of running them to failure.
2. Alert operators when torque climbs above about 50 Nm or power leaves the 3.5-9 kW window.
3. Avoid sustained low-speed operation when the process-to-air temperature gap is small.

## Limitations
- Synthetic data, single train/test split, and no cost model for false alarms versus missed failures.
- Next step: put a rand value on downtime versus unnecessary maintenance to choose the alert threshold.

## Files
- `01_analysis.sql`: the SQL analysis
- `02_analysis_and_model.py`: cleaning, feature engineering, model, charts
- `charts/`: visuals used above
- `ai4i2020.csv`: source data
