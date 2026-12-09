# Long-term sickness absence during emerging adulthood: continuous- and discrete-time survival models

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25020315.svg)](https://doi.org/10.5281/zenodo.25020315) [![tests](https://github.com/martingorosito/ltsa-continuous-discrete-survival/actions/workflows/tests.yml/badge.svg)](https://github.com/martingorosito/ltsa-continuous-discrete-survival/actions/workflows/tests.yml)

Code accompanying the paper:

> Gorosito, M. A., Yazidi, A., Hermansen, Å., Berg, B., Øiestad, B. E., Grotle, M., Richardsen, K. R.,
> & Haugerud, H. (2026). Exploring risk factors for long-term sickness absence during emerging
> adulthood: Continuous and discrete time models using Young-HUNT data on psychological distress and
> chronic pain. *International Journal of Medical Informatics*, 106551.
> https://doi.org/10.1016/j.ijmedinf.2026.106551

## About the paper

Long-term sickness absence (LTSA) in young adults has important consequences for later labour
market participation. The paper uses two adolescent cohorts of the Young-HUNT Study (1995–1997 and
2006–2008), linked to national registry data on sickness absence benefits, with LTSA defined as an
absence of at least 90 or at least 180 days.

- **Associations**: crude and adjusted Cox models and Kaplan–Meier curves compare the risk of LTSA
  between adolescents with chronic pain, psychological distress, their co-occurrence, or neither.
- **Prediction**: six continuous-time survival models (CoxPH, CoxNet, Gradient Boosting, Random
  Survival Forest, Extra Survival Trees and DeepSurv) are compared with seven discrete-time models
  (classifiers applied to person-period data with one-year intervals: Logistic Regression, Gradient
  Boosting, Random Forest, Extra Trees, CatBoost, LightGBM and a multi-layer perceptron).
- **Risk factors**: SurvSHAP(t) and hazard ratios (continuous time) and SHAP and odds ratios
  (discrete time) identify the predictors of LTSA in each cohort.

**The results of the study are reported in the paper.** This repository contains the analysis
code only.

## Toy data and differences from the paper

The Young-HUNT and registry data cannot be shared. So that the code can be run,
`src/generate_toy_data.py` creates two synthetic cohorts with the same structure as the analysis
files (26 and 27 predictors, a four-level exposure group and two time-to-event outcomes), but:

- variables have generic names (`NumVar_1`, `BinVar_1`, `OrdVar_1`, …) and generic codes;
- the exposure groups are labelled C1–C4 (C1 is the reference group), the cohorts `cohort1` and
  `cohort2`, and the two event definitions outcome `A` (more common) and outcome `B` (stricter and
  rarer), with times in months;
- event times are simulated from a proportional hazards model with random effects.

**Results and figures in `results/` and `figures/` are produced from the toy data and do not match
those in the paper.** Please refer to the paper for the actual results.

Other differences from the analysis in the paper:

- The figure of LTSA recipients by calendar year (Fig. 1) is not included, since the toy data have
  no calendar dates; notebook 1 plots the cumulative incidence over follow-up instead. In the toy
  data the adjusted Cox models use two generic covariates in place of sex and parental education.
- The hyperparameter grids in `settings/grid_settings.yml` are examples that contain the values
  used in the paper (`settings/models.yml`); the original grids are not included, and DeepSurv is
  not part of the grid search.

## Repository structure

```
├── data/                   toy cohorts (generated, not tracked by git)
├── figures/                figures produced by the notebooks
├── notebooks/
│   ├── 01_descriptives_km_cox.ipynb   events by exposure group, Kaplan-Meier curves, Cox models
│   ├── 02_grid_search.ipynb           hyperparameter search (continuous and discrete time)
│   ├── 03_continuous_models.ipynb     continuous-time models, 10-fold cross-validation
│   ├── 04_discrete_models.ipynb       discrete-time models, 10-fold cross-validation
│   └── 05_explanations.ipynb          SurvSHAP(t) and hazard ratios; SHAP and odds ratios
├── results/                tables produced by the notebooks
├── settings/
│   ├── dtypes_cohort1.yml  predictors of cohort 1
│   ├── dtypes_cohort2.yml  predictors of cohort 2
│   ├── grid_settings.yml   hyperparameter grids
│   └── models.yml          model settings by cohort and outcome, evaluation times, explained models
├── src/
│   ├── generate_toy_data.py  synthetic cohorts
│   └── helpers.py            data preparation, DeepSurv and discrete-time wrappers, metrics, plots
├── requirements.txt
└── LICENSE
```

## How to run

Requires Python 3.8 or later.

```bash
python -m venv .venv
.venv\Scripts\activate             # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
python src/generate_toy_data.py    # writes data/cohort1.csv and data/cohort2.csv
jupyter notebook notebooks/
```

Run the notebooks in order. Notebook 2 is optional: notebooks 3–5 use the settings in
`settings/models.yml`. With the full settings (10 folds, two cohorts, two outcomes, large ensembles),
notebooks 3 and 4 take a long time on a laptop CPU; lower `cv_folds` or `n_estimators` in
`settings/models.yml` for a quick run.

## License

MIT (see `LICENSE`).

## Citation

If you use this code, please cite the paper above.


The code itself is archived on Zenodo: [10.5281/zenodo.25020315](https://doi.org/10.5281/zenodo.25020315) (all versions).