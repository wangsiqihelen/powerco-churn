# PowerCo Customer Churn

An end-to-end churn analysis that asks a practical question: **how can a retention team find
more likely churners without letting overall classification accuracy collapse?**

Using a frozen 60/20/20 train/validation/historical-holdout design, the selected class-weighted
Random Forest increased fixed-holdout recall from **7.0% to 34.9% (4.95×)** while maintaining
**85.4% accuracy**. The change reduced false negatives from 264 to 185 and raised F1 from
12.8% to 31.7%.

## Explore the analysis

1. [Exploratory data analysis](notebooks/01_eda.ipynb) — data structure, quality, customer dimensions, price behavior, and churn associations.
2. [Feature engineering](notebooks/02_feature_engineering.ipynb) — date, price-window, tariff-shape, and exact month-change features.
3. [Modeling and business evaluation](notebooks/03_modeling_business_evaluation.ipynb) — model selection, threshold tradeoffs, bootstrap intervals, gain/lift, and recommendations.

## Business context

PowerCo is a fictional energy retailer with an imbalanced churn problem: only **9.7%** of the
14,606 customers churned. A majority prediction therefore exceeds 90% accuracy while finding
no churners. For a retention team, ranking and identifying at-risk customers matters more than
maximizing accuracy alone.

The modeling objective is consequently explicit: **maximize validation recall subject to at
least 85% validation accuracy**. Accuracy is a constraint; recall determines the operating
point.

## Data source and problem framing

This is an independent portfolio analysis of the public
[BCG Data Science Job Simulation on Forage](https://www.theforage.com/simulations/bcg/data-science-ccdz).
It is an educational case study—not a claim of work performed for BCG or a commercial energy
client. The raw simulation data is included for reproducibility; its source terms remain
separate from this repository's MIT-licensed code. See [DATA_NOTICE.md](DATA_NOTICE.md).

The feature table combines customer profile, consumption, forecasts, margins, product
holdings, gas status, tenure, and contract timing with monthly prices:

- Mean, maximum, and variability over 12-, 6-, and 3-month windows.
- Off-peak, peak, and mid-peak variable/fixed price differences.
- December-minus-January changes that require both exact months.
- Date features anchored to a documented `2016-01-01` modeling snapshot.

IDs are retained for traceability but excluded from modeling. Imputation and one-hot encoding
are fitted inside each training pipeline to prevent validation/test leakage.

## Baseline versus improved model

Standard, class-weighted, and balanced Random Forests plus XGBoost received the same search
budget: eight randomized configurations, three-fold stratified CV, and average precision as
the tuning score. Each model's threshold was selected on validation data only. The
class-weighted Random Forest won the predeclared rule at threshold **0.35**.

| Validation candidate | Threshold | Accuracy | Precision | Recall | F1 | PR-AUC | CV average precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard Random Forest | 0.24 | 85.7% | 26.3% | 26.4% | 26.4% | 22.7% | 23.7% |
| **Class-weighted Random Forest** | **0.35** | **85.1%** | **26.1%** | **29.2%** | **27.6%** | **25.4%** | **24.6%** |
| Balanced Random Forest | 0.59 | 85.4% | 26.8% | 28.9% | 27.8% | 23.4% | 22.1% |
| XGBoost | 0.40 | 85.3% | 25.8% | 27.1% | 26.4% | 27.8% | **26.3%** |

XGBoost had the strongest cross-validated ranking score, but it did not win the validation
recall rule. The fixed historical holdout was not used to reverse that decision.

| Fixed historical holdout metric | Standard RF at 0.50 | Selected model | Selected 95% CI |
|---|---:|---:|---:|
| Accuracy | 90.7% | **85.4%** | 84.1%–86.7% |
| Precision | 71.4% | **29.0%** | 24.2%–33.9% |
| Recall | 7.0% | **34.9%** | 29.3%–40.3% |
| F1 | 12.8% | **31.7%** | 26.9%–36.3% |
| PR-AUC | 28.3% | **30.3%** | 25.2%–35.8% |
| Top-decile lift | 2.77× | **3.16×** | — |

The 5,000-sample paired bootstrap estimates the recall improvement at **+27.8 percentage
points**, with a 95% interval of **+22.3 to +33.0 points**. These intervals quantify
historical-holdout customer sampling uncertainty for the frozen models; they do not include retraining
variability.

![Fixed-holdout baseline and selected-model metrics](reports/figures/model_comparison.png)

### Why lower precision can still be useful

The baseline's 71.4% precision looks excellent because it predicts churn for only 28 people
and misses 264 of 284 churners. The selected model predicts 341 high-risk customers, of whom
99 churned: **29.0% precision and 34.9% recall**.

That precision should not be read in isolation. Against a 9.7% churn base rate, the selected
group is **2.99× enriched**. Roughly one in 3.4 contacted customers churned, compared with one
in 10.3 customers without prioritization. Whether that is economical depends on contact and
offer cost.

![Fixed-holdout confusion matrices](reports/figures/confusion_matrices.png)

## Gain and lift

A retention team usually has a capacity constraint, making model ranking more useful than a
single binary threshold:

| Targeting capacity | Customers | Churners captured | Capture rate | Response rate | Lift |
|---|---:|---:|---:|---:|---:|
| Top 10% risk | 293 | 90 | **31.7%** | 30.7% | **3.16×** |
| Top 20% risk | 585 | 134 | **47.2%** | 22.9% | **2.36×** |

Randomly contacting 20% of customers would capture roughly 20% of churners. The model captures
47.2%, and its top-20% capture has a bootstrap 95% interval of **41.8%–52.6%**.

![Cumulative gains and lift by risk decile](reports/figures/gain_lift.png)

## Feature importance and bin-level analysis

Fixed-holdout permutation importance places electricity margin, contract timing, tenure, maximum
power, renewal timing, and consumption ahead of most price-change features. Pricing contributes
signal, but the evidence does not support it as the sole or dominant churn driver.

![Fixed-holdout permutation importance](reports/figures/permutation_importance.png)

Training-only quintile analysis makes several relationships easier to explain:

- Net electricity margin rises from a 6.8% churn rate in the lowest bin to 15.5% in the highest.
- The shortest-tenure group churns at 13.9%, versus roughly 6.7%–7.4% in the longest groups.
- Contract time remaining has a weaker downward relationship with churn.
- December–January off-peak price change is comparatively weak and non-monotonic; the missing
  group contains only 15 customers and has a deliberately wide interval.

These are associations rather than causal effects. Error bars are 95% Wilson intervals and
every point reports its training-sample count.

![Training-only feature bins](reports/figures/feature_bins.png)

## Post-hoc feature experiment

After the original historical-holdout result had already been examined, four new target-free
feature groups were proposed from the expanded EDA. To avoid selecting them against that result,
feature ablation used only the original train+validation population with five outer folds and
three inner folds for threshold selection.

| Development nested OOF feature set | Accuracy | Recall | PR-AUC | Top-decile lift |
|---|---:|---:|---:|---:|
| Existing 91 predictors | 85.5% | 30.1% | 27.7% | 2.93× |
| + Margin–tenure interaction | 85.8% | 30.3% | 27.9% | 2.95× |
| + Price trends | 85.6% | 30.1% | 27.4% | 2.93× |
| + Tariff structure | 85.6% | **30.5%** | 27.6% | **2.96×** |
| + Event timing | 85.8% | 29.4% | 27.8% | 2.89× |
| + Margin–tenure and tariff structure | **85.9%** | 30.0% | **27.9%** | 2.91× |

The declared rule selected tariff structure, but its recall improvement was only 0.35
percentage points and the paired-bootstrap interval crossed zero. A full four-model trial then
selected XGBoost, but the fixed historical holdout was worse than the existing production
model:

| Fixed historical holdout | Existing model | Tariff-feature trial |
|---|---:|---:|
| Accuracy | **85.4%** | 85.0% |
| Precision | **29.0%** | 27.2% |
| Recall | **34.9%** | 32.4% |
| F1 | **31.7%** | 29.6% |
| PR-AUC | **30.3%** | 29.5% |

The project therefore keeps the simpler 91-predictor class-weighted Random Forest. The
modeling table has 93 columns in total: 91 predictors, the customer ID, and the target. This is a
useful negative result: intuitive tariff and interaction features did not produce a robust
generalization improvement, and they were not retained merely to make the pipeline look more
complex.

![Nested OOF feature ablation](reports/figures/feature_ablation.png)

## Business recommendation

- For a limited contact team, prioritize the top risk decile: it captures 31.7% of churners
  while contacting about 10% of customers.
- If capacity allows, expanding to the top 20% captures 47.2%, though response rate falls from
  30.7% to 22.9%.
- Use the 0.35 operating threshold for relatively low-cost outreach. A high-cost discount needs
  a stricter, contribution-margin-based threshold because the selected model creates 242 false
  positives on the fixed historical holdout.
- Validate any discount or retention offer with an A/B test. The included offer analysis is a
  sensitivity scenario, not evidence that a discount causes customers to stay.

![Illustrative retention-offer sensitivity](reports/figures/business_sensitivity.png)

## Limitations and future work

- The public simulation has no dated churn outcomes suitable for honest out-of-time validation.
- The source describes the customer features only as a January 2016 snapshot and provides no
  field-level `available_at` timestamps. Some renewal and product-modification dates fall after
  the project's `2016-01-01` reference date. They are retained for comparability with the
  educational case, but their point-in-time availability is ambiguous. A production-grade
  extension should reconstruct every feature as of a verified prediction cutoff, remove any
  post-cutoff events, and rerun model selection and evaluation.
- The fixed historical holdout was examined before the post-hoc feature experiment, so the
  experiment relies primarily on nested development OOF results rather than claiming a newly
  independent confirmation sample.
- Observation-level bootstrap intervals do not capture model-training or data-generation
  uncertainty; repeated nested CV would address the former.
- Probabilities should be calibrated before being treated as customer-level churn risks.
- A production decision requires contribution margin, contact cost, offer redemption, and
  operational capacity—not only classification metrics.
- A randomized experiment or uplift model is required to estimate incremental treatment effect.
- Experiment tracking and model/data versioning would be needed for production deployment.

## Reproduce the analysis

Python 3.11 is the supported runtime.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

make data
make ablation
make train
make evaluate
make notebooks
make test
```

The generated prediction contract is `id`, `actual_churn`, `predicted_churn`,
`churn_probability`, and `decision_threshold`, written to
`artifacts/test_predictions.csv` without an extra index.

```text
├── data/raw/                 # Published simulation datasets
├── data/processed/           # Reproducible, Git-ignored model table
├── notebooks/                # EDA, feature, and modeling/business narratives
├── src/powerco_churn/        # Validated package and command-line workflow
├── tests/                    # Leakage, ranking, bootstrap, and feature tests
├── reports/figures/          # Versioned charts used in this README
└── artifacts/                # Versioned report tables; large models/predictions stay ignored
```
