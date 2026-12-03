import re
import numpy as np
import pandas as pd
from ucimlrepo import fetch_ucirepo

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, FunctionTransformer

from src.config import split_seed, test_size, validation_split


def clean_column_names(df):
    # XGBoost does not allow the characters [ ] < in feature names,
    # e.g. "Air temperature [K]" -> "Air_temperature_K"
    new_names = []

    for name in df.columns:
        name = re.sub(r"[\[\]<>]", "", name)
        name = name.strip().replace(" ", "_").replace("-", "_")
        new_names.append(name)

    df.columns = new_names
    return df


# Failure-type columns in AI4I. Useful for EDA, but must not be
# included as model inputs because they introduce target leakage.
AI4I_FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]


# Dataset 1: Adult Income (UCI id 2)
# Task: predict whether a person earns more than $50K per year
def load_adult_raw():
    df = fetch_ucirepo(id=2).data.original.copy()

    # Remove extra spaces around categorical values
    for col in df.select_dtypes(include=["object", "string"]):
        df[col] = df[col].str.strip()

    # Replace missing-value placeholders with NaN
    df = df.replace("?", np.nan)

    # Remove trailing periods from income labels
    df["income"] = df["income"].str.rstrip(".")

    return df


def load_adult():
    df = load_adult_raw()

    # Target variable: 1 if income > 50K, else 0
    y = (df["income"] == ">50K").astype(int)

    # Remove the target, redundant education feature and census sampling weight
    X = df.drop(columns=["income", "education", "fnlwgt"])

    # Retain identical feature combinations because they may represent
    # different individuals, including individuals with different incomes.
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    X = clean_column_names(X)

    return X, y


# Dataset 2: AI4I 2020 Predictive Maintenance (UCI id 601)
# Task: predict whether a machine fails
def load_ai4i_raw():
    df = fetch_ucirepo(id=601).data.original.copy()
    return clean_column_names(df)


def load_ai4i():
    df = load_ai4i_raw()

    # Target variable: 1 if the machine failed, else 0
    y = df["Machine_failure"].astype(int)

    # Remove identifiers and failure-type columns to prevent target leakage
    X = df.drop(columns=["UDI", "UID", "Product_ID", "Machine_failure",
                         *AI4I_FAILURE_MODES], errors="ignore")

    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    return X, y


# Load a dataset by name: load_dataset("adult") or load_dataset("ai4i")
DATASETS = {
    "adult": load_adult,
    "ai4i": load_ai4i,
}


def load_dataset(name):
    key = name.lower()

    if key not in DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {list(DATASETS)}")

    X, y = DATASETS[key]()

    # Standardize categorical missing values for sklearn preprocessing
    _, categorical_cols = feature_types(X)

    for col in categorical_cols:
        X[col] = X[col].astype(object)
        X[col] = X[col].where(X[col].notna(), np.nan)

    return X, y


# Load the full cleaned dataset, including target and dropped columns, for EDA
RAW_DATASETS = {
    "adult": load_adult_raw,
    "ai4i": load_ai4i_raw,
}


def load_raw(name):
    key = name.lower()

    if key not in RAW_DATASETS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {list(RAW_DATASETS)}")

    return RAW_DATASETS[key]()


# Separate numerical and categorical features
def feature_types(X):
    categorical_cols = X.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric_cols = [col for col in X.columns if col not in categorical_cols]

    return numeric_cols, categorical_cols


# Create a stratified 80/20 training/test split
def split(X, y, seed=split_seed):
    return train_test_split(X, y, test_size=test_size,
                            stratify=y, random_state=seed)


# Create a stratified 60/20/20 training, validation and test split
# All model notebooks use this function to ensure identical partitions
def prepare_dataset(name, seed=split_seed):
    X, y = load_dataset(name)

    # Reserve 20% of the original dataset for final testing
    X_train_full, X_test, y_train_full, y_test = split(X, y, seed=seed)

    # Reserve 25% of the remaining 80% for validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=validation_split,
        stratify=y_train_full, random_state=seed
    )

    # Verify that no observation appears in multiple partitions
    assert not set(X_train.index) & set(X_val.index)
    assert not set(X_train.index) & set(X_test.index)
    assert not set(X_val.index) & set(X_test.index)

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
    }


# Preprocessing
# Skewed numerical features selected through EDA for log transformation
# Used only by logistic regression and neural network
LOG_COLUMNS = ["capital_gain", "capital_loss", "Rotational_speed"]


def _safe_log1p(x):
    # Gaussian measurement noise can introduce negative values.
    # Clip before applying log1p to avoid invalid logarithms.
    return np.log1p(np.clip(x, 0, None))


def make_preprocessor(X_train, mode="impute"):
    numeric_cols, categorical_cols = feature_types(X_train)

    if mode == "impute":
        # Logistic regression and neural network: impute, log-transform skewed
        # columns, standardize, one-hot encode and preserve missingness information.
        log_cols = [c for c in numeric_cols if c in LOG_COLUMNS]
        other_cols = [c for c in numeric_cols if c not in LOG_COLUMNS]

        return ColumnTransformer([
            ("log", make_pipeline(FunctionTransformer(_safe_log1p, feature_names_out="one-to-one"),
                                  SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler()), log_cols),
            ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                      StandardScaler()), other_cols),
            ("categorical", make_pipeline(SimpleImputer(strategy="constant", fill_value="Missing"),
                                          OneHotEncoder(handle_unknown="ignore")), categorical_cols),
        ])

    elif mode == "forest":
        # Random forest: impute missing values and one-hot encode categories.
        # Tree-based models do not require standardization or log transformation.
        return ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median", add_indicator=True), numeric_cols),
            ("categorical", make_pipeline(SimpleImputer(strategy="constant", fill_value="Missing"),
                                          OneHotEncoder(handle_unknown="ignore")), categorical_cols),
        ])

    elif mode == "native":
        # XGBoost: preserve missing values so the model can learn
        # default split directions during training.
        numeric_steps = "passthrough"
        categorical_steps = OrdinalEncoder(handle_unknown="use_encoded_value",
                                           unknown_value=np.nan,
                                           encoded_missing_value=np.nan)

    elif mode == "impute_ordinal":
        # XGBoost with explicit imputation: retain ordinal encoding and
        # original numerical scales for comparison with native handling.
        numeric_steps = SimpleImputer(strategy="median")
        categorical_steps = make_pipeline(SimpleImputer(strategy="most_frequent"),
                                          OrdinalEncoder(handle_unknown="use_encoded_value",
                                                         unknown_value=np.nan))

    else:
        raise ValueError("mode must be 'impute', 'forest', 'native' or 'impute_ordinal'")

    return ColumnTransformer([
        ("numeric", numeric_steps, numeric_cols),
        ("categorical", categorical_steps, categorical_cols),
    ])


if __name__ == "__main__":
    for name in DATASETS:
        X, y = load_dataset(name)
        data = prepare_dataset(name)

        print(f"\n===== {name.upper()} =====")
        print("Rows, columns:", X.shape)
        print("Training size:", len(data["X_train"]))
        print("Validation size:", len(data["X_val"]))
        print("Test size:", len(data["X_test"]))
        print(f"Fraction of positives: {y.mean():.3f}")

        missing_counts = X.isna().sum()

        print("Missing values per column:")
        print(missing_counts[missing_counts > 0] if missing_counts.sum() > 0 else "  none")