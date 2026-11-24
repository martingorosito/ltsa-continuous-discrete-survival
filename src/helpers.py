"""Helper functions: data preparation, continuous- and discrete-time survival models, metrics and plots."""

import itertools

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (enables IterativeImputer)
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sksurv.ensemble import ExtraSurvivalTrees, GradientBoostingSurvivalAnalysis, RandomSurvivalForest
from sksurv.functions import StepFunction
from sksurv.linear_model import CoxnetSurvivalAnalysis, CoxPHSurvivalAnalysis
from sksurv.metrics import (brier_score, concordance_index_censored, concordance_index_ipcw,
                            cumulative_dynamic_auc, integrated_brier_score)
from sksurv.util import Surv

GROUP_NAMES = ['C1', 'C2', 'C3', 'C4']
OUTCOMES = ['A', 'B']        # the two definitions of the event
EVENT, TIME = 'Event', 'Time'


# ----------------------------------------------------------------------------- Data

def load_cohort(path, dtypes, outcome='A'):
    """Predictors (ordered numerical, ordinal, boolean, categorical), outcome (`Event`, `Time`) for
    the chosen event definition, and variable groups."""
    df = pd.read_csv(path, sep=';')
    groups = {g: list(dtypes.get(g) or []) for g in ['Numerical', 'Ordinal', 'Boolean', 'Categorical']}
    x = df[groups['Numerical'] + groups['Ordinal'] + groups['Boolean'] + groups['Categorical']]
    y = df[[f'Event_{outcome}', f'Time_{outcome}']].set_axis([EVENT, TIME], axis=1)
    return x, y, groups


def to_surv(y):
    """Outcome as the structured array used by scikit-survival."""
    return Surv.from_arrays(event=y[EVENT].astype(bool).values, time=y[TIME].values)


def _to_int(X):
    return pd.DataFrame(np.rint(X)).astype(int)


def prepare_features(x_train, groups, *others):
    """Impute and encode the training data and any other data sets (all steps fitted on the training
    data): iterative imputation, numerical and ordinal predictors scaled to [0, 1], binary predictors
    unchanged, categorical predictors one-hot encoded (first level dropped)."""
    num, ordi, boo, cat = groups['Numerical'], groups['Ordinal'], groups['Boolean'], groups['Categorical']
    columns = list(x_train.columns)
    imputer = IterativeImputer(min_value=x_train.min().values, max_value=x_train.max().values, random_state=0)
    encoder = ColumnTransformer([
        ('Number', MinMaxScaler(), num + ordi),
        ('Boolean', FunctionTransformer(_to_int), boo),
        ('Category', Pipeline([('to_int', FunctionTransformer(_to_int)),
                               ('one-hot', OneHotEncoder(handle_unknown='ignore', drop='first', sparse_output=False))]), cat),
    ], sparse_threshold=0)

    def transform(x, fit=False):
        x_imp = pd.DataFrame(imputer.fit_transform(x) if fit else imputer.transform(x), columns=columns)
        return encoder.fit_transform(x_imp) if fit else encoder.transform(x_imp)

    out = [transform(x_train, fit=True)] + [transform(x) for x in others]
    names = num + ordi + boo + list(encoder.named_transformers_['Category']['one-hot'].get_feature_names_out(cat))
    out = [pd.DataFrame(o, columns=names) for o in out]
    return out[0] if not others else out


# ----------------------------------------------------------------------------- Models

class DeepSurv:
    """DeepSurv (Katzman et al.): Cox proportional hazards model with a neural network, trained with
    pycox. Exposes the same methods as the scikit-survival models (fit, predict,
    predict_survival_function, predict_cumulative_hazard_function). 10% of the training data are
    held out for early stopping."""

    def __init__(self, hidden_units=64, dropout=0.1, batch_size=1024, learning_rate=0.007,
                 epochs=100, patience=50, seed=0):
        self.hidden_units, self.dropout = hidden_units, dropout
        self.batch_size, self.learning_rate = batch_size, learning_rate
        self.epochs, self.patience, self.seed = epochs, patience, seed

    def fit(self, X, y):
        import torch
        import torchtuples as tt
        from pycox.models import CoxPH

        torch.manual_seed(self.seed)
        X = np.asarray(X, dtype='float32')
        event, time = y['event'].astype('float32'), y['time'].astype('float32')
        idx_tr, idx_val = train_test_split(np.arange(len(X)), test_size=0.1, stratify=event, random_state=self.seed)
        n_in = X.shape[1]
        net = torch.nn.Sequential(
            torch.nn.BatchNorm1d(n_in), torch.nn.Linear(n_in, self.hidden_units), torch.nn.ReLU(),
            torch.nn.BatchNorm1d(self.hidden_units), torch.nn.Dropout(self.dropout),
            torch.nn.Linear(self.hidden_units, 1))
        self.model_ = CoxPH(net, tt.optim.SGD(momentum=0.9, dampening=0.5))
        self.model_.optimizer.set_lr(self.learning_rate)
        self.model_.fit(X[idx_tr], (time[idx_tr], event[idx_tr]), self.batch_size, self.epochs,
                        [tt.callbacks.EarlyStopping(patience=self.patience)], verbose=False,
                        val_data=(X[idx_val], (time[idx_val], event[idx_val])), val_batch_size=self.batch_size)
        self.model_.compute_baseline_hazards(X, (time, event))
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype='float32')).flatten()

    def _step_functions(self, frame, return_array):
        if return_array:
            return frame.values.T
        return np.array([StepFunction(x=frame.index.values, y=frame.iloc[:, i].values) for i in range(frame.shape[1])])

    def predict_survival_function(self, X, return_array=False):
        return self._step_functions(self.model_.predict_surv_df(np.asarray(X, dtype='float32')), return_array)

    def predict_cumulative_hazard_function(self, X, return_array=False):
        return self._step_functions(self.model_.predict_cumulative_hazards(np.asarray(X, dtype='float32')), return_array)


class DiscreteTimeModel:
    """Discrete-time survival model built from any binary classifier.

    The data are restructured into person-period format: each participant contributes one row per
    interval of follow-up (default 12 months) until the event or censoring, and the target is 1 only
    in the interval in which the event occurs. The interval is added as a categorical predictor
    (one-hot, first interval dropped). The classifier estimates the hazard h_k, the probability of
    the event in interval k given survival up to it; survival is S(k) = prod_j<=k (1 - h_j).
    Exposes the same methods as the scikit-survival models."""

    def __init__(self, classifier, interval_months=12):
        self.classifier = classifier
        self.interval_months = interval_months

    def _intervals(self, n):
        return pd.DataFrame({f'Interval_{k + 1}': 0 for k in range(1, self.n_intervals_)}, index=range(n))

    def person_period(self, X, y=None):
        """Person-period rows. With an outcome `y`: the observed intervals of each participant and the
        target; without: every interval for every participant (for prediction)."""
        X = pd.DataFrame(X).reset_index(drop=True)
        if y is not None:
            n_obs = np.clip(np.ceil(y['time'] / self.interval_months).astype(int), 1, self.n_intervals_)
        else:
            n_obs = np.full(len(X), self.n_intervals_)
        ids = np.repeat(np.arange(len(X)), n_obs)
        k = np.concatenate([np.arange(n) for n in n_obs])
        rows = X.iloc[ids].reset_index(drop=True)
        dummies = self._intervals(len(rows))
        for j in range(1, self.n_intervals_):
            dummies[f'Interval_{j + 1}'] = (k == j).astype(int)
        rows = pd.concat([rows, dummies], axis=1)
        rows['_id'], rows['_interval'] = ids, k
        if y is None:
            return rows
        target = np.zeros(len(rows), dtype=int)
        last = np.cumsum(n_obs) - 1
        target[last] = y['event'].astype(int)
        return rows, target

    def fit(self, X, y):
        self.n_intervals_ = int(np.ceil(y['time'].max() / self.interval_months))
        rows, target = self.person_period(X, y)
        self.feature_names_ = [c for c in rows.columns if not c.startswith('_')]
        self.classifier.fit(rows[self.feature_names_], target)
        return self

    def hazards(self, X):
        """Interval hazards, one row per participant and one column per interval."""
        rows = self.person_period(X)
        h = self.classifier.predict_proba(rows[self.feature_names_])[:, 1]
        return np.clip(h, 1e-8, 1 - 1e-8).reshape(len(X), self.n_intervals_)

    def _grid(self):
        return self.interval_months * np.arange(self.n_intervals_ + 1)

    def predict(self, X):
        """Risk score: cumulative hazard at the end of follow-up."""
        return -np.log(1 - self.hazards(X)).sum(axis=1)

    def predict_survival_function(self, X, return_array=False):
        surv = np.hstack([np.ones((len(X), 1)), np.cumprod(1 - self.hazards(X), axis=1)])
        return surv if return_array else np.array([StepFunction(x=self._grid(), y=s) for s in surv])

    def predict_cumulative_hazard_function(self, X, return_array=False):
        chf = np.hstack([np.zeros((len(X), 1)), np.cumsum(-np.log(1 - self.hazards(X)), axis=1)])
        return chf if return_array else np.array([StepFunction(x=self._grid(), y=c) for c in chf])


MODEL_CLASSES = {
    'GradientBoostingSurvivalAnalysis': GradientBoostingSurvivalAnalysis,
    'RandomSurvivalForest': RandomSurvivalForest,
    'ExtraSurvivalTrees': ExtraSurvivalTrees,
    'CoxnetSurvivalAnalysis': CoxnetSurvivalAnalysis,
    'CoxPHSurvivalAnalysis': CoxPHSurvivalAnalysis,
    'DeepSurv': DeepSurv,
}
CLASSIFIERS = {
    'LogisticRegression': LogisticRegression,
    'GradientBoostingClassifier': GradientBoostingClassifier,
    'RandomForestClassifier': RandomForestClassifier,
    'ExtraTreesClassifier': ExtraTreesClassifier,
    'CatBoostClassifier': CatBoostClassifier,
    'LGBMClassifier': LGBMClassifier,
    'MLPClassifier': MLPClassifier,
}


def build_model(name, params, deepsurv_settings=None, interval_months=12):
    """Create a survival model from its name and hyperparameters: a continuous-time model, DeepSurv
    (settings in `deepsurv_settings`, overridden by `params`) or a discrete-time model built from
    one of the CLASSIFIERS."""
    if name == 'DeepSurv':
        return DeepSurv(**{**(deepsurv_settings or {}), **params})
    if name in CLASSIFIERS:
        return DiscreteTimeModel(CLASSIFIERS[name](**params), interval_months)
    return MODEL_CLASSES[name](**params)


# ----------------------------------------------------------------------------- Metrics

def evaluation_times(y_train, y_eval, start=12, step=6):
    """Time grid within the follow-up of both the training and the evaluation data."""
    upper = min(y_train['time'].max(), y_eval['time'][y_eval['event']].max(), y_eval['time'].max() - 1)
    return np.arange(start, upper, step)


def evaluate(model, X, y_train, y_eval, times, calibration_times=()):
    """Uno's and Harrell's C-index, cumulative dynamic AUC (curve and mean), integrated Brier score
    and Brier score at the calibration times, plus the predicted survival at those times."""
    risk = model.predict(X)
    surv = model.predict_survival_function(X)
    chf = model.predict_cumulative_hazard_function(X)
    auc_t, mean_auc = cumulative_dynamic_auc(y_train, y_eval, np.vstack([f(times) for f in chf]), times)
    metrics = {
        'c_index_uno': concordance_index_ipcw(y_train, y_eval, risk, tau=times[-1])[0],
        'c_index_harrell': concordance_index_censored(y_eval['event'], y_eval['time'], risk)[0],
        'mean_auc': mean_auc,
        'ibs': integrated_brier_score(y_train, y_eval, np.asarray([f(times) for f in surv]), times),
    }
    pred_surv = {}
    for t in calibration_times:
        if times[0] <= t <= times[-1]:
            pred_surv[t] = np.array([f(t) for f in surv])
            metrics[f'brier_{t // 12}y'] = brier_score(y_train, y_eval, pred_surv[t], t)[1][0]
    return metrics, pd.Series(auc_t, index=times), pred_surv


def cross_validate(x, y, groups, models, deepsurv_settings, n_folds=10, times_cfg=None,
                   calibration_times=(), x_val=None, y_val=None, seed=0, verbose=True, interval_months=12):
    """Stratified k-fold cross-validation of several survival models. In each fold the preprocessing
    is fitted on the training folds, and each model is evaluated on the training folds ('train'),
    the held-out fold ('test') and, if given, an external validation set ('validation').

    Returns (metrics, auc_curves, calibration):
    - metrics: one row per model, fold and data set;
    - auc_curves: {data set: {model: [AUC(t) per fold]}};
    - calibration: {data set: {model: (pred_surv {t: array}, y)}}, with the test folds concatenated
      and the validation predictions averaged over the fold models.
    """
    from sklearn.model_selection import StratifiedKFold

    times_cfg = times_cfg or {'start': 12, 'step': 6}
    y_s = to_surv(y)
    y_val_s = to_surv(y_val) if y_val is not None else None
    kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rows = []
    sets = ['train', 'test'] + (['validation'] if x_val is not None else [])
    auc_curves = {s: {m: [] for m in models} for s in sets}
    cal_preds = {s: {m: {t: [] for t in calibration_times} for m in models} for s in ['test', 'validation']}
    test_index = []

    for fold, (tr, te) in enumerate(kfold.split(x, y[EVENT]), start=1):
        data = prepare_features(x.iloc[tr], groups, x.iloc[te], *([x_val] if x_val is not None else []))
        X = {'train': data[0], 'test': data[1]}
        Y = {'train': y_s[tr], 'test': y_s[te]}
        if x_val is not None:
            X['validation'], Y['validation'] = data[2], y_val_s
        test_index.append(te)

        for name, params in models.items():
            model = build_model(name, params, deepsurv_settings, interval_months).fit(X['train'], Y['train'])
            for s in sets:
                times = evaluation_times(Y['train'], Y[s], **times_cfg)
                metrics, auc_t, pred = evaluate(model, X[s], Y['train'], Y[s], times, calibration_times)
                rows.append({'model': name, 'fold': fold, 'data': s, **metrics})
                auc_curves[s][name].append(auc_t)
                if s in cal_preds:
                    for t in calibration_times:
                        cal_preds[s][name][t].append(pred.get(t, np.full(len(X[s]), np.nan)))
        if verbose:
            print(f'Fold {fold}/{n_folds} done')

    order = np.concatenate(test_index)
    calibration = {'test': {}, 'validation': {}}
    for name in models:
        calibration['test'][name] = ({t: np.concatenate(v) for t, v in cal_preds['test'][name].items()}, y_s[order])
        if x_val is not None:
            calibration['validation'][name] = ({t: np.mean(v, axis=0) for t, v in cal_preds['validation'][name].items()}, y_val_s)
    return pd.DataFrame(rows), auc_curves, calibration


def summarise_cv(metrics, columns=('c_index_harrell', 'mean_auc', 'ibs')):
    """Mean and 95% CI across folds of each metric, by model and data set."""
    return (metrics.groupby(['model', 'data'])[list(columns)]
            .agg(lambda v: mean_ci(v)).reset_index())


def mean_ci(values, decimals=3):
    """Mean and 95% t-distribution confidence interval across folds, as 'mean [low, high]'."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    mean = values.mean()
    low, high = stats.t.interval(0.95, len(values) - 1, loc=mean, scale=stats.sem(values))
    return f'{mean:.{decimals}f} [{low:.{decimals}f}, {high:.{decimals}f}]'


def bootstrap_cox_hr(X, y, n_bootstrap=1000, seed=0):
    """Hazard ratios from a Cox model with 95% bootstrap percentile CIs."""
    rng = np.random.default_rng(seed)
    coefs = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(X), len(X))
        try:
            coefs.append(CoxPHSurvivalAnalysis().fit(X.iloc[idx], y[idx]).coef_)
        except (ValueError, np.linalg.LinAlgError):
            continue
    coefs = np.array(coefs)
    hr = pd.DataFrame({'HR': np.exp(coefs.mean(axis=0)),
                       'HR_lower': np.exp(np.percentile(coefs, 2.5, axis=0)),
                       'HR_upper': np.exp(np.percentile(coefs, 97.5, axis=0))}, index=X.columns)
    hr['significant'] = (hr['HR_lower'] > 1) | (hr['HR_upper'] < 1)
    return hr.sort_values('HR', ascending=False)


# ----------------------------------------------------------------------------- Plots

def plot_auc_over_time(auc_curves, title):
    """Mean cumulative dynamic AUC over time (with 95% CI across folds) for each model."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for model_name, curves in auc_curves.items():
        arr = pd.concat(curves, axis=1)
        mean, sem = arr.mean(axis=1), arr.sem(axis=1)
        ax.plot(arr.index / 12, mean, label=model_name)
        ax.fill_between(arr.index / 12, mean - 1.96 * sem, mean + 1.96 * sem, alpha=0.2)
    ax.set(xlabel='Time (years)', ylabel='Cumulative dynamic AUC', title=title)
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
    ax.grid(True, alpha=0.5)
    return fig


def _slope_citl(pred, obs, n_bootstrap=1000, seed=42):
    """Calibration slope and intercept (calibration-in-the-large) on the log(-log) scale, bootstrapped."""
    eps = 1e-6
    data = np.column_stack([np.log(-np.log(np.clip(pred, eps, 1 - eps))), np.log(-np.log(np.clip(obs, eps, 1 - eps)))])
    rng = np.random.default_rng(seed)
    slopes, citls = [], []
    for _ in range(n_bootstrap):
        s = data[rng.integers(0, len(data), len(data))]
        if np.ptp(s[:, 0]) == 0:
            continue
        reg = LinearRegression().fit(s[:, [0]], s[:, 1])
        slopes.append(reg.coef_[0])
        citls.append(reg.intercept_)
    return np.mean(slopes), np.percentile(slopes, [2.5, 97.5]), np.mean(citls), np.percentile(citls, [2.5, 97.5])


def plot_calibration(pred_surv, y_eval, title, n_bins=10):
    """Predicted vs. observed (Kaplan-Meier) survival by decile of predicted survival, at each time
    point in `pred_surv` ({time: predicted survival per sample})."""
    from lifelines import KaplanMeierFitter

    fig, axes = plt.subplots(1, len(pred_surv), figsize=(4.5 * len(pred_surv), 5), sharey=True, squeeze=False)
    for ax, (t, pred) in zip(axes[0], pred_surv.items()):
        df = pd.DataFrame({'pred': pred, 'time': y_eval['time'], 'event': y_eval['event']})
        df['bin'] = pd.qcut(df['pred'], q=n_bins, labels=False, duplicates='drop')
        centers, observed, low, high = [], [], [], []
        for _, b in df.groupby('bin'):
            if len(b) < 5:
                continue
            kmf = KaplanMeierFitter().fit(b['time'], event_observed=b['event'])
            ci = kmf.confidence_interval_
            centers.append(b['pred'].mean())
            observed.append(kmf.predict(t))
            low.append(np.interp(t, ci.index, ci.iloc[:, 0]))
            high.append(np.interp(t, ci.index, ci.iloc[:, 1]))
        lims = [min(centers + low), 1]
        ax.plot(lims, lims, 'k--', label='Perfect calibration')
        ax.plot(centers, observed, 'o-', label='Observed survival')
        ax.fill_between(centers, low, high, alpha=0.2, label='95% CI')
        title_t = f't = {t // 12} years'
        if len(centers) > 2:
            slope, slope_ci, citl, citl_ci = _slope_citl(np.array(centers), np.array(observed))
            title_t += f'\nSlope {slope:.2f} [{slope_ci[0]:.2f}, {slope_ci[1]:.2f}]\nCITL {citl:.2f} [{citl_ci[0]:.2f}, {citl_ci[1]:.2f}]'
        ax.set(title=title_t, xlabel='Predicted survival probability')
        ax.grid(True)
    axes[0][0].set_ylabel('Observed survival (Kaplan-Meier)')
    axes[0][0].legend(loc='lower right')
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_hazard_ratios(hr, ax, title=None, label='Hazard ratio'):
    """Forest plot of hazard (or odds) ratios in columns HR, HR_lower, HR_upper (non-significant ones in grey)."""
    ypos = np.arange(len(hr))[::-1]
    for y, (_, r) in zip(ypos, hr.iterrows()):
        colour, alpha = ('darkblue', 1) if r['significant'] else ('grey', 0.4)
        ax.errorbar(r['HR'], y, xerr=[[r['HR'] - r['HR_lower']], [r['HR_upper'] - r['HR']]],
                    fmt='o', color='black', ecolor=colour, elinewidth=3, capsize=4, alpha=alpha)
    ax.set_yticks(ypos, hr.index)
    ax.axvline(1, color='grey', linestyle='--')
    ax.set_xscale('log')
    ax.set_xlabel(f'{label} (95% CI)')
    ax.grid(True)
    if title:
        ax.set_title(title)


def plot_survshap_importance(result, timestamps, hr=None, max_vars=15, title=None):
    """Mean absolute SurvSHAP(t) value over time for the most important variables; if hazard ratios
    are given, a forest plot is drawn alongside."""
    data = result.sort_values('aggregated_change', ascending=False).head(max_vars)
    time_cols = [c for c in data.columns if c.startswith('t = ')]
    if hr is None:
        fig, ax1 = plt.subplots(figsize=(14, 7))
    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8), gridspec_kw={'width_ratios': [2, 1]})
        plot_hazard_ratios(hr, ax2, 'Cox proportional hazards model')
    styles = itertools.cycle(itertools.product(['-', '--', '-.', ':'], ['#377eb8', '#ff7f00', '#4daf4a', '#f781bf', '#a65628', '#984ea3', '#999999', '#e41a1c']))
    for _, row in data.iterrows():
        ls, colour = next(styles)
        ax1.plot(np.asarray(timestamps) / 12, row[time_cols].values.astype(float), ls, color=colour, lw=2.5, label=row['variable_name'])
    ax1.set(xlabel='Time (years)', ylabel='mean(|SHAP value|)', title=title)
    ax1.legend(frameon=False, bbox_to_anchor=(1.0, 1), loc='upper left' if hr is None else 'upper right')
    ax1.grid(True, alpha=0.5)
    fig.tight_layout()
    return fig


def plot_survshap_lines(full_result, timestamps, variable, title=None):
    """SurvSHAP(t) curve of one variable for every explained individual, coloured by its value."""
    data = full_result[full_result['variable_name'] == variable]
    if 'B' in data:
        data = data[data['B'] == 0]
    time_cols = [c for c in data.columns if c.startswith('t = ')]
    values = data['variable_value'].astype(float)
    norm = plt.Normalize(values.min(), values.max())
    cmap = plt.get_cmap('viridis')
    fig, ax = plt.subplots(figsize=(12, 4))
    for (_, row), v in zip(data.iterrows(), values):
        ax.plot(np.asarray(timestamps) / 12, row[time_cols].values.astype(float), color=cmap(norm(v)), lw=0.6)
    ax.axhline(0, color='k', lw=0.8)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label=f'{variable} (scaled value)')
    ax.set(xlabel='Time (years)', ylabel='SHAP value', title=title or variable)
    ax.grid(True, alpha=0.5)
    fig.tight_layout()
    return fig


def bootstrap_lr_or(X, y, n_bootstrap=1000, seed=0, **lr_params):
    """Odds ratios from a logistic regression (person-period data) with 95% bootstrap percentile
    CIs. Returned with the same column names as `bootstrap_cox_hr` (HR = odds ratio here)."""
    lr_params = {'C': 0.1, 'solver': 'saga', 'max_iter': 1000, **lr_params}
    rng = np.random.default_rng(seed)
    coefs = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, len(X), len(X))
        coefs.append(LogisticRegression(**lr_params).fit(X.iloc[idx], y[idx]).coef_.ravel())
    coefs = np.array(coefs)
    ors = pd.DataFrame({'HR': np.exp(coefs.mean(axis=0)),
                        'HR_lower': np.exp(np.percentile(coefs, 2.5, axis=0)),
                        'HR_upper': np.exp(np.percentile(coefs, 97.5, axis=0))}, index=X.columns)
    ors['significant'] = (ors['HR_lower'] > 1) | (ors['HR_upper'] < 1)
    return ors.sort_values('HR', ascending=False)


def combine_dummies(shap_values, data, prefix, name=None):
    """Merge the SHAP values of a group of one-hot columns (e.g. 'Interval_*') into one feature: the
    SHAP values are summed and the feature value is the index of the active category (0 = dropped
    reference category)."""
    cols = [c for c in shap_values.columns if c.startswith(prefix)]
    name = name or prefix.rstrip('_')
    shap_values, data = shap_values.copy(), data.copy()
    shap_values[name] = shap_values[cols].sum(axis=1)
    data[name] = (data[cols].values * np.arange(1, len(cols) + 1)).sum(axis=1)
    return shap_values.drop(columns=cols), data.drop(columns=cols)


def plot_shap_summary_with_ratios(shap_values, data, ratios, max_display=15, title=None):
    """SHAP summary (beeswarm) plot and, alongside, a forest plot of the predictors' odds ratios
    (the time-interval dummies are left out of the plot; they remain in the saved table)."""
    ratios = ratios[~ratios.index.str.startswith('Interval_')]
    import shap

    fig = plt.figure(figsize=(20, 8))
    ax1 = fig.add_subplot(1, 2, 1)
    explanation = shap.Explanation(values=shap_values.values, data=data.values, feature_names=list(shap_values.columns))
    shap.plots.beeswarm(explanation, max_display=max_display, show=False, plot_size=None)
    ax1.set_title(title or 'SHAP values')
    ax2 = fig.add_subplot(1, 2, 2)
    plot_hazard_ratios(ratios, ax2, 'Logistic regression', label='Odds ratio')
    fig.tight_layout()
    return fig


def plot_shap_scatter(shap_values, data, variable, colour_by='Interval', title=None):
    """SHAP value of one predictor against its value, coloured by the time interval."""
    fig, ax = plt.subplots(figsize=(7, 5))
    sc = ax.scatter(data[variable], shap_values[variable], c=data[colour_by], cmap='viridis', s=8, alpha=0.7)
    fig.colorbar(sc, ax=ax, label=f'{colour_by} (0 = first)')
    ax.axhline(0, color='k', lw=0.8)
    ax.set(xlabel=f'{variable} (scaled value)', ylabel='SHAP value', title=title or variable)
    ax.grid(True, alpha=0.5)
    fig.tight_layout()
    return fig


def save_figure(fig, path, formats=('png', 'svg'), dpi=300):
    """Save a figure in the given formats."""
    for fmt in formats:
        fig.savefig(f'{path}.{fmt}', format=fmt, dpi=dpi, bbox_inches='tight')
