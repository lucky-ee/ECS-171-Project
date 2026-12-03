from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import MNAR_COLUMNS, noise_scale


# Check that a corruption rate is between 0 and 1
def _check_rate(rate: float) -> None:
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"rate must be between 0 and 1, got {rate}")


# Missing Completely At Random: in each chosen column, blank out a random
# fraction of the values that are currently present. Which cells go missing
# has nothing to do with their values.
def inject_missing_mcar(X: pd.DataFrame, rate: float, rng: np.random.Generator,
                        columns: list[str] | None = None) -> pd.DataFrame:
    _check_rate(rate)
    X = X.copy()
    columns = list(X.columns) if columns is None else columns

    for col in columns:
        observed = np.flatnonzero(X[col].notna().to_numpy())
        num_remove = int(round(rate * len(observed)))

        if num_remove == 0:
            continue

        # Integer columns must support NaN before introducing missing values
        if pd.api.types.is_integer_dtype(X[col]):
            X[col] = X[col].astype(float)

        rows = rng.choice(observed, size=num_remove, replace=False)
        X.iloc[rows, X.columns.get_loc(col)] = np.nan

    return X


# Missing Not At Random: blank out a fraction of the observed values in one
# numeric column. Larger values (or smaller values if upper_tail=False)
# receive greater sampling weights based on their ranks.
def inject_missing_mnar(X: pd.DataFrame, rate: float, rng: np.random.Generator,
                        column: str, upper_tail: bool = True) -> pd.DataFrame:
    _check_rate(rate)

    if not pd.api.types.is_numeric_dtype(X[column]):
        raise TypeError(f"MNAR needs a numeric column; {column!r} is {X[column].dtype}")

    X = X.copy()

    values = X[column]
    observed = np.flatnonzero(values.notna().to_numpy())
    num_remove = int(round(rate * len(observed)))

    if num_remove == 0:
        return X

    # Rank 1 = least likely to be removed, rank n = most likely
    ranks = values.iloc[observed].rank(method="average",
                                       ascending=upper_tail).to_numpy()
    weights = ranks / ranks.sum()

    rows = rng.choice(observed, size=num_remove, replace=False, p=weights)

    # Convert integer columns to float before inserting NaN
    if pd.api.types.is_integer_dtype(X[column]):
        X[column] = X[column].astype(float)

    X.iloc[rows, X.columns.get_loc(column)] = np.nan

    return X


# Create false labels by changing a fraction of labels to a wrong class.
# symmetric=True  -> any row can be flipped; for binary labels, 0 becomes 1
#                    and 1 becomes 0.
# symmetric=False -> only positive labels are flipped to 0.
def flip_labels(y: pd.Series, rate: float, rng: np.random.Generator,
                symmetric: bool = True) -> pd.Series:
    _check_rate(rate)
    y = y.copy()

    if rate == 0:
        return y

    classes = np.unique(y.to_numpy())

    if symmetric:
        if len(classes) < 2:
            raise ValueError("need at least two classes to flip labels")

        candidates = np.arange(len(y))

    else:
        if set(classes) - {0, 1}:
            raise ValueError("symmetric=False expects 0/1 labels")

        candidates = np.flatnonzero(y.to_numpy() == 1)

    num_flip = int(round(rate * len(candidates)))

    if num_flip == 0:
        return y

    rows = rng.choice(candidates, size=num_flip, replace=False)

    if symmetric:
        old = y.iloc[rows].to_numpy()

        # Pick a random offset so the new class is never the old one
        old_idx = np.searchsorted(classes, old)
        offsets = rng.integers(1, len(classes), size=num_flip)
        new = classes[(old_idx + offsets) % len(classes)]

    else:
        new = np.zeros(num_flip, dtype=y.dtype)

    y.iloc[rows] = new

    return y


# Introduce inaccurate numerical measurements using Gaussian noise.
# Use training feature standard deviations for consistent noise scaling
# across training and validation partitions.
def perturb_features(X: pd.DataFrame, rate: float, rng: np.random.Generator,
                     noise_scale: float = 1.0,
                     feature_scales: pd.Series | None = None) -> pd.DataFrame:
    _check_rate(rate)

    if not np.isfinite(noise_scale) or noise_scale < 0:
        raise ValueError("noise_scale must be finite and non-negative")

    X = X.copy()

    if rate == 0 or noise_scale == 0:
        return X

    numeric_cols = X.select_dtypes(include="number").columns

    # Calculate feature scales if training statistics were not supplied
    if feature_scales is None:
        feature_scales = X[numeric_cols].std()

    for col in numeric_cols:
        observed = np.flatnonzero(X[col].notna().to_numpy())
        num_noisy = int(round(rate * len(observed)))
        std = feature_scales[col]

        if num_noisy == 0 or not np.isfinite(std) or std == 0:
            continue

        rows = rng.choice(observed, size=num_noisy, replace=False)

        # Convert integer columns to float before adding Gaussian noise
        X[col] = X[col].astype(float)
        noise = rng.normal(0.0, noise_scale * std, size=num_noisy)
        X.iloc[rows, X.columns.get_loc(col)] += noise

    return X


# Prepare corrupted datasets using the same procedure for every model.
# Training, validation and test partitions use independent random streams.
def prepare_experiment(clean_data, dataset_name, corruption_type, rate, seed):
    _check_rate(rate)

    data = {key: value.copy(deep=True) for key, value in clean_data.items()}

    streams = np.random.SeedSequence(seed).spawn(3)
    train_rng = np.random.default_rng(streams[0])
    val_rng = np.random.default_rng(streams[1])
    test_rng = np.random.default_rng(streams[2])

    if corruption_type in ("clean", "clean_imputed"):
        return data

    # MCAR: introduce randomly missing feature values
    if corruption_type in ("mcar", "mcar_imputed", "mcar_test", "mcar_imputed_test"):
        data["X_train"] = inject_missing_mcar(data["X_train"], rate, rng=train_rng)
        data["X_val"] = inject_missing_mcar(data["X_val"], rate, rng=val_rng)

        # Supplemental experiments also introduce missingness during inference
        if corruption_type.endswith("_test"):
            data["X_test"] = inject_missing_mcar(data["X_test"], rate, rng=test_rng)

    # MNAR: introduce value-dependent missingness in selected numerical features
    elif corruption_type in ("mnar", "mnar_imputed"):
        for column in MNAR_COLUMNS[dataset_name]:
            data["X_train"] = inject_missing_mnar(data["X_train"], rate,
                                                 rng=train_rng, column=column)
            data["X_val"] = inject_missing_mnar(data["X_val"], rate,
                                               rng=val_rng, column=column)

    # Measurement noise: use original training statistics for both partitions
    elif corruption_type == "noise":
        feature_scales = clean_data["X_train"].select_dtypes(include="number").std()

        data["X_train"] = perturb_features(data["X_train"], rate, rng=train_rng,
                                           noise_scale=noise_scale,
                                           feature_scales=feature_scales)
        data["X_val"] = perturb_features(data["X_val"], rate, rng=val_rng,
                                         noise_scale=noise_scale,
                                         feature_scales=feature_scales)

    # Label noise: introduce incorrect training and validation labels
    elif corruption_type == "label_flip":
        data["y_train"] = flip_labels(data["y_train"], rate, rng=train_rng)
        data["y_val"] = flip_labels(data["y_val"], rate, rng=val_rng)

    else:
        raise ValueError(f"Unknown corruption type: {corruption_type}")

    # Test labels must remain unchanged in every experimental condition
    pd.testing.assert_series_equal(data["y_test"], clean_data["y_test"])

    # Primary experiments must preserve original test features
    if not corruption_type.endswith("_test"):
        pd.testing.assert_frame_equal(data["X_test"], clean_data["X_test"])

    return data


# Record the actual amount of corruption introduced into a partition.
# This is particularly important for MNAR because only selected features
# are corrupted, rather than every feature in the dataset.
def corruption_statistics(original_X, corrupted_X, original_y, corrupted_y):
    observed = original_X.notna()
    newly_missing = observed & corrupted_X.isna()

    changed_observed = (observed & corrupted_X.notna()
                        & original_X.ne(corrupted_X))

    observed_count = int(observed.to_numpy().sum())
    missing_count = int(newly_missing.to_numpy().sum())
    changed_count = int(changed_observed.to_numpy().sum())

    return {
        "original_missing_rate": original_X.isna().to_numpy().mean(),
        "final_missing_rate": corrupted_X.isna().to_numpy().mean(),
        "newly_missing_count": missing_count,
        "actual_missing_corruption_rate": missing_count / max(observed_count, 1),
        "changed_feature_count": changed_count,
        "actual_feature_noise_rate": changed_count / max(observed_count, 1),
        "actual_label_flip_rate": float(original_y.ne(corrupted_y).mean()),
    }