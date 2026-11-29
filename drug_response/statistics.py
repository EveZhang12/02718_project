"""Paired cell bootstrap, undefined correlations and Holm-adjusted drug comparisons."""
import itertools
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

def regression_metrics(y, prediction):
    y, p = (np.asarray(y, dtype=float), np.asarray(prediction, dtype=float))
    if y.ndim != 1 or y.shape != p.shape or (not len(y)) or (not (np.isfinite(y).all() and np.isfinite(p).all())):
        raise ValueError('Metrics require nonempty, finite, aligned one-dimensional arrays')
    reason = None
    if len(y) < 3:
        reason = 'fewer_than_3_observations'
    elif np.unique(y).size < 2:
        reason = 'constant_target'
    elif np.unique(p).size < 2:
        reason = 'constant_prediction'
    return {'n': len(y), 'rmse': float(np.sqrt(np.mean((y - p) ** 2))), 'spearman': float(spearmanr(y, p).statistic) if reason is None else None, 'spearman_undefined_reason': reason}

def per_drug_metrics(rows, prediction, training_counts=None):
    if len(rows) != len(prediction):
        raise ValueError('Prediction and row lengths differ')
    frame = rows[['cell_id', 'drug_id', 'response']].copy()
    frame['prediction'] = prediction
    records = []
    for drug, group in frame.groupby('drug_id', sort=True):
        if group.cell_id.duplicated().any():
            raise ValueError('Per-drug metrics require one observation per cell; evaluate screens/groups separately')
        record = {'drug_id': drug, **regression_metrics(group.response, group.prediction)}
        record['n_training_cells'] = int(training_counts.get(drug, 0)) if training_counts is not None else None
        record['count_floor_met'] = bool(record['n_training_cells'] >= 50 and len(group) >= 30) if training_counts is not None else None
        records.append(record)
    return pd.DataFrame(records)

def finite_mean(values):
    x = np.asarray(values, dtype=float)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else None

def weighted_ranks(values, weights):
    order = np.argsort(values, kind='stable')
    sorted_values = np.asarray(values)[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    group_counts = np.add.reduceat(weights[:, order], starts, axis=1)
    ranks = np.cumsum(group_counts, axis=1) - (group_counts - 1) / 2
    inverse = np.empty(len(values), dtype=int)
    inverse[order] = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(values)]))
    return ranks[:, inverse]

def weighted_spearman(y, p, weights):
    n = weights.sum(1)
    center = (n + 1) / 2
    ry = weighted_ranks(y, weights) - center[:, None]
    rp = weighted_ranks(p, weights) - center[:, None]
    numerator = (weights * ry * rp).sum(1)
    denominator = np.sqrt((weights * ry ** 2).sum(1) * (weights * rp ** 2).sum(1))
    valid = (n >= 3) & (denominator > 0)
    result = np.full(len(weights), np.nan)
    np.divide(numerator, denominator, out=result, where=valid)
    return result

def interval(values):
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    return [float(v) for v in np.quantile(x, [0.025, 0.975])] if len(x) else [None, None]

def holm(values, family_size):
    valid = [(i, float(p)) for i, p in enumerate(values) if p is not None and np.isfinite(p)]
    if len(valid) > family_size:
        raise ValueError('Number of tests exceeds the prespecified family size.')
    output, previous = ([None] * len(values), 0.0)
    for rank, (index, p) in enumerate(sorted(valid, key=lambda item: item[1])):
        previous = max(previous, min(1.0, (family_size - rank) * p))
        output[index] = previous
    return output

def column_nanmean(array, axis):
    n = np.isfinite(array).sum(axis=axis)
    return np.divide(np.nansum(array, axis=axis), n, out=np.full(np.shape(n), np.nan, dtype=float), where=n > 0)

def paired_test(delta):
    delta = np.asarray(delta, dtype=float)
    delta = delta[np.isfinite(delta)]
    if not len(delta):
        return (None, 0)
    if not np.any(delta != 0):
        return (1.0, len(delta))
    return (float(wilcoxon(delta, alternative='two-sided', zero_method='wilcox').pvalue), len(delta))

def evaluate_panel(frame, panel_ids, definitions, replicates=1000, seed=1718, contrasts=None):
    """Definitions map a method to its target/prediction columns on identical rows."""
    if replicates < 1 or frame.duplicated(['cell_id', 'drug_id']).any():
        raise ValueError('Expected positive replicates and unique cell-drug pairs.')
    methods = list(definitions)
    pairs = list(itertools.combinations(methods, 2)) if contrasts is None else list(contrasts)
    ids = sorted(panel_ids)
    if set(ids) - set(frame.drug_id):
        raise ValueError('Panel contains drugs absent from the evaluation data.')
    if not ids:
        return {'summary': [], 'per_drug': pd.DataFrame(), 'contrasts': pd.DataFrame(), 'per_drug_contrasts': pd.DataFrame(), 'bootstrap_rmse': np.empty((0, len(methods), replicates)), 'bootstrap_spearman': np.empty((0, len(methods), replicates))}
    cells = sorted(frame.cell_id.unique())
    mapping = {cell: i for i, cell in enumerate(cells)}
    counts = np.random.default_rng(seed).multinomial(len(cells), np.full(len(cells), 1 / len(cells)), size=replicates)
    rmse = np.full((len(ids), len(methods), replicates), np.nan)
    rho = np.full_like(rmse, np.nan)
    points = []
    for d, drug in enumerate(ids):
        group = frame.loc[frame.drug_id.eq(drug)]
        weights = counts[:, [mapping[cell] for cell in group.cell_id]]
        n = weights.sum(1)
        center = (n + 1) / 2
        ranks = {}
        point = {'drug_id': drug, 'n_evaluation_cells': len(group)}
        for m, method in enumerate(methods):
            target_column, prediction_column = definitions[method]
            y, p = (group[target_column].to_numpy(float), group[prediction_column].to_numpy(float))
            score = regression_metrics(y, p)
            point[f'{method}_rmse'], point[f'{method}_spearman'] = (score['rmse'], score['spearman'])
            weighted_error = (weights * (y - p) ** 2).sum(1)
            rmse[d, m] = np.sqrt(np.divide(weighted_error, n, out=np.full(replicates, np.nan), where=n > 0))
            if score['spearman'] is not None:
                for column, values in [(target_column, y), (prediction_column, p)]:
                    if column not in ranks:
                        rank = weighted_ranks(values, weights) - center[:, None]
                        ranks[column] = (rank, (weights * rank ** 2).sum(1))
                ry, vy = ranks[target_column]
                rp, vp = ranks[prediction_column]
                denominator = np.sqrt(vy * vp)
                np.divide((weights * ry * rp).sum(1), denominator, out=rho[d, m], where=(n >= 3) & (denominator > 0))
            for key, values in [('rmse', rmse[d, m]), ('spearman', rho[d, m])]:
                low, high = interval(values)
                point[f'{method}_{key}_ci_lower'], point[f'{method}_{key}_ci_upper'] = (low, high)
        points.append(point)
    per_drug = pd.DataFrame(points)
    summaries = []
    for m, method in enumerate(methods):
        mr = np.mean(rmse[:, m], axis=0)
        sr = column_nanmean(rho[:, m], axis=0)
        summaries.append({'method': method, 'n_drugs': len(ids), 'n_records': int(per_drug.n_evaluation_cells.sum()), 'n_cells': frame.loc[frame.drug_id.isin(ids), 'cell_id'].nunique(), 'rmse': finite_mean(per_drug[f'{method}_rmse']), 'spearman': finite_mean(per_drug[f'{method}_spearman']), 'n_defined_spearman_drugs': int(per_drug[f'{method}_spearman'].notna().sum()), 'rmse_ci95': interval(mr), 'spearman_ci95': interval(sr), 'valid_rmse_replicates': int(np.isfinite(mr).sum()), 'valid_spearman_replicates': int(np.isfinite(sr).sum())})
    comparisons, drug_differences = ([], [])
    for first, second in pairs:
        i, j = (methods.index(first), methods.index(second))
        delta_rmse = per_drug[f'{first}_rmse'] - per_drug[f'{second}_rmse']
        delta_rho = per_drug[f'{first}_spearman'] - per_drug[f'{second}_spearman']
        boot_delta_rmse = rmse[:, i] - rmse[:, j]
        boot_delta_rho = rho[:, i] - rho[:, j]
        p_rmse, n_rmse = paired_test(delta_rmse)
        p_rho, n_rho = paired_test(delta_rho)
        comparisons.append({'first': first, 'second': second, 'rmse_difference': finite_mean(delta_rmse), 'spearman_difference': finite_mean(delta_rho), 'rmse_difference_ci95': interval(np.mean(boot_delta_rmse, axis=0)), 'spearman_difference_ci95': interval(column_nanmean(boot_delta_rho, axis=0)), 'rmse_raw_p': p_rmse, 'spearman_raw_p': p_rho, 'n_rmse_drugs': n_rmse, 'n_spearman_drugs': n_rho, 'n_first_lower_rmse': int((delta_rmse < 0).sum()), 'n_first_higher_rmse': int((delta_rmse > 0).sum())})
        for d, drug in enumerate(ids):
            rci, sci = (interval(boot_delta_rmse[d]), interval(boot_delta_rho[d]))
            drug_differences.append({'drug_id': drug, 'first': first, 'second': second, 'rmse_difference': delta_rmse.iloc[d], 'rmse_difference_ci_lower': rci[0], 'rmse_difference_ci_upper': rci[1], 'spearman_difference': delta_rho.iloc[d], 'spearman_difference_ci_lower': sci[0], 'spearman_difference_ci_upper': sci[1]})
    return {'summary': summaries, 'per_drug': per_drug, 'contrasts': pd.DataFrame(comparisons), 'per_drug_contrasts': pd.DataFrame(drug_differences), 'bootstrap_rmse': rmse, 'bootstrap_spearman': rho}
