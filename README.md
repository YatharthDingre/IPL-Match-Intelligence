# IPL Match Intelligence

**Predicting match-win probability and next-over outcomes for IPL run chases — an individual Machine Learning course project.**

Author: Yatharth Dingre (JLU09074) · Subject: Machine Learning

## Overview

In a T20 chase the match state changes every over, yet a scoreboard alone cannot say who is winning or what comes next. This project applies classical machine-learning models to historical IPL ball-by-ball data (2008–2025) to:

- estimate the **chasing team's win probability** before each over, and
- forecast the **next over's outcomes** — runs, wicket risk, and the chance of 10+ runs —

plus a manual-input **Streamlit app** for demonstration (no live feed).

## Dataset

- **IPL Dataset** by Chaitanya (Kaggle, CC0), compiled from Cricsheet:
  https://www.kaggle.com/datasets/chaitu20/ipl-dataset2008-2025
- 278,205 deliveries · 1,169 matches · 18 seasons (2008–2025) · 64 columns
- Cricsheet source data: https://cricsheet.org/downloads/ipl_json.zip (attribution required)
- The raw CSV is **not** committed here — download it from Kaggle and place it at
  `data/IPL original.csv`. The notebooks never modify the original file.

## Project structure

```
├── app.py                 # Streamlit demo app (manual inputs, no live feed)
├── notebooks/
│   ├── 03–04  feature engineering & validation
│   ├── 05     match-length audit (standard 20-over matches only)
│   ├── 06     PCA experiment (kept as experiment — not deployed)
│   ├── 07–10  baseline vs tree-model comparisons
│   ├── 11–13  venue & input audits
│   ├── 14–15  hyperparameter tuning + probability calibration
│   ├── 16–17  frozen-model tests on the unseen 2025 season
│   ├── 18     save final models (models/final_v1)
│   ├── 19–20  boosting experiments (exploratory only)
│   └── 21–22  K-Means and logistic-GD experiments (report-only)
├── figures/               # charts used in the report
├── data/reference/        # small audit reference tables
├── report/                # final report with cover page (Yatharth_09074_MLProject.pdf + .docx)
├── poster/                # A4 project poster
└── presentation/          # final slide deck
```

## How to run

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Download the Kaggle CSV into data/IPL original.csv (see Dataset)
# 2. Run notebooks in order — notebook 18 writes the final models to models/final_v1
streamlit run app.py               # Apple Silicon: .venv/bin/python -m streamlit run app.py
```

## Methods (course concepts used)

- **Chronological train/test splits** — no random shuffle, so no time leakage
- **Logistic regression vs random forests** for the win-probability task
- **Random forests** for the three next-over targets; **probability calibration** for 10+ runs
- **PCA experiment**: 3 components keep 96.21% variance, but the no-PCA model scored better (Brier 0.185 vs 0.189) → not deployed
- **K-Means clustering** (experiment): k = 2 is the best of k = 2…8 (silhouette 0.395) and separates early chases from later ones on a PCA plane — reported only
- **Gradient-descent study** (experiment): logistic-regression loss at learning rate 0.5 converges to 0.4563, matching scikit-learn — reported only
- **Boosting** (AdaBoost, XGBoost) explored as an extra experiment only — not deployed

## Results — frozen models on the unseen 2025 season

| Target | Metric | Our model | Simple reference |
|---|---|---|---|
| Win probability | Brier score | **0.177** | 0.252 |
| Win probability | Accuracy | **75.1%** | — |
| Next-over runs | MAE | **3.864** | 4.031 |
| Wicket in next over | Brier score | **0.193** | 0.199 |
| 10+ runs in next over | Brier score | **0.245** | 0.266 |

## Notes & limitations

- Standard 20-over matches only; rain-affected and ambiguous overs are excluded.
- The app takes **manual inputs** — it does not fetch live scores.
- Probabilities, not guarantees: wicket and 10+ recall at the 0.5 threshold is low.
- Trained model artifacts are not committed; retrain locally with
  `notebooks/18_save_final_models.ipynb`.

## Acknowledgements

- Dataset: "IPL Dataset" by Chaitanya (CC0) on Kaggle, compiled from
  [Cricsheet](https://cricsheet.org) ball-by-ball data.
- Built with scikit-learn, pandas, and Streamlit.
