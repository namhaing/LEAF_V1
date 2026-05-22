"""Feature selection — 3-method voting (variance, correlation, MI).

Pure functions. Produces a ranked DataFrame that can be inspected to justify
the choice of context_features in config/default.yaml.

NOTE: This is an EXPLORATORY step. The final 8-feature list is hard-coded
in config; running this script just regenerates the supporting analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def variance_score(X: pd.DataFrame) -> pd.Series:
    """Variance per feature. Higher = more discriminative info."""
    return X.var()


def correlation_with_target(X: pd.DataFrame, y: pd.Series) -> pd.Series:
    """Absolute Pearson correlation with target."""
    return X.corrwith(y).abs()


def mutual_information(X: pd.DataFrame, y: pd.Series, random_state: int = 42) -> pd.Series:
    """Mutual information score with target. Catches non-linear relationships."""
    from sklearn.feature_selection import mutual_info_regression
    from sklearn.preprocessing import StandardScaler

    X_scaled = StandardScaler().fit_transform(X.fillna(X.mean()))
    scores = mutual_info_regression(X_scaled, y.fillna(0), random_state=random_state)
    return pd.Series(scores, index=X.columns)


def remove_redundant(X: pd.DataFrame, corr_with_target: pd.Series, threshold: float = 0.9) -> list[str]:
    """For each pair of features with |corr| > threshold, drop the one with
    weaker target correlation."""
    corr_matrix = X.corr().abs().copy()
    arr = corr_matrix.values.copy()
    np.fill_diagonal(arr, 0)
    corr_matrix = pd.DataFrame(arr, index=corr_matrix.index, columns=corr_matrix.columns)

    redundant = set()
    for col in corr_matrix.columns:
        highly_corr = corr_matrix[col][corr_matrix[col] > threshold].index.tolist()
        for other in highly_corr:
            if corr_with_target.get(col, 0) < corr_with_target.get(other, 0):
                redundant.add(col)
            else:
                redundant.add(other)
    return [c for c in X.columns if c not in redundant]


def vote_features(
    X: pd.DataFrame,
    y: pd.Series,
    variance_quantile: float = 0.5,
    correlation_quantile: float = 0.05,
    mi_quantile: float = 0.5,
    redundancy_threshold: float = 0.9,
    random_state: int = 42,
) -> pd.DataFrame:
    """3-method voting. Each feature gets 0-3 votes; recommend keeping votes==3.

    Returns: DataFrame with columns [feature, variance, corr_with_target,
                                     mutual_info, variance_pass, corr_pass,
                                     mi_pass, votes]
    """
    X = X.replace([np.inf, -np.inf], np.nan).copy()
    X = X.fillna(X.mean())
    y = y.fillna(0)

    var_scores = variance_score(X)
    corr_scores = correlation_with_target(X, y)
    mi_scores = mutual_information(X, y, random_state=random_state)

    var_pass = var_scores[var_scores > var_scores.quantile(variance_quantile)].index
    corr_pass_raw = corr_scores[corr_scores > corr_scores.quantile(correlation_quantile)].index
    # Apply redundancy filter on correlation-passed features
    corr_pass = remove_redundant(X[corr_pass_raw], corr_scores, threshold=redundancy_threshold)
    mi_pass = mi_scores[mi_scores > mi_scores.quantile(mi_quantile)].index

    df = pd.DataFrame({
        "feature": X.columns,
        "variance": var_scores.values,
        "corr_with_target": corr_scores.values,
        "mutual_info": mi_scores.loc[X.columns].values,
    })
    df["variance_pass"] = df["feature"].isin(var_pass).astype(int)
    df["corr_pass"] = df["feature"].isin(corr_pass).astype(int)
    df["mi_pass"] = df["feature"].isin(mi_pass).astype(int)
    df["votes"] = df["variance_pass"] + df["corr_pass"] + df["mi_pass"]
    return df.sort_values("votes", ascending=False).reset_index(drop=True)
