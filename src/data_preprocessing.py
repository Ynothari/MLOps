"""
data_preprocessing.py — Data ingestion, preprocessing, and artifact persistence.

Implements the full preprocessing pipeline for the MLFlowOps churn prediction system:
  - load_or_generate_data: load raw CSV or fall back to synthetic data
  - preprocess: build and fit sklearn ColumnTransformer pipeline, split into train/test
  - save_artifacts: persist processed CSVs and serialized preprocessor
"""

import logging
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


# ---------------------------------------------------------------------------
# Task 2.1 — load_or_generate_data
# ---------------------------------------------------------------------------

def load_or_generate_data(params: dict) -> pd.DataFrame:
    """Load raw CSV from params or generate a synthetic classification dataset.

    Args:
        params: Full params dict loaded from params.yaml.

    Returns:
        A pandas DataFrame containing the raw feature matrix plus a 'target' column.
    """
    raw_path = params["data"]["raw_path"]

    if os.path.exists(raw_path):
        logger.info("Loading raw data from %s", raw_path)
        df = pd.read_csv(raw_path)
        logger.info("Loaded %d rows, %d columns from %s", len(df), len(df.columns), raw_path)
        return df

    # Fallback: generate synthetic data
    synthetic = params["data"]["synthetic"]
    n_samples = synthetic["n_samples"]
    n_features = synthetic["n_features"]
    n_informative = synthetic["n_informative"]
    random_state = params["data"]["random_state"]

    logger.info(
        "Raw CSV not found at '%s'. Generating synthetic dataset "
        "(n_samples=%d, n_features=%d, n_informative=%d, random_state=%d).",
        raw_path, n_samples, n_features, n_informative, random_state,
    )

    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        random_state=random_state,
    )

    feature_cols = [f"feature_{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=feature_cols)
    df["target"] = y

    logger.info("Synthetic dataset generated: %d rows, %d columns.", len(df), len(df.columns))
    return df


# ---------------------------------------------------------------------------
# Task 2.2 — preprocess
# ---------------------------------------------------------------------------

def preprocess(df: pd.DataFrame, params: dict) -> tuple:
    """Apply imputation, encoding, scaling, and train/test split to raw data.

    Detects categorical columns (dtype object or category) and numeric columns
    (dtype int or float) automatically. Builds a ColumnTransformer with:
      - Numeric pipeline:     SimpleImputer(strategy=median) → StandardScaler
      - Categorical pipeline: SimpleImputer(strategy=most_frequent) → OneHotEncoder

    Args:
        df:     Raw DataFrame including the target column ('target' or last column).
        params: Full params dict loaded from params.yaml.

    Returns:
        Tuple of (train_df, test_df, fitted_sklearn_pipeline) where train_df and
        test_df are DataFrames of the transformed features plus the target column,
        and fitted_sklearn_pipeline is the fitted ColumnTransformer Pipeline.
    """
    preprocessing_cfg = params["preprocessing"]
    data_cfg = params["data"]

    test_size = data_cfg["test_size"]
    random_state = data_cfg["random_state"]
    numeric_strategy = preprocessing_cfg["numeric_impute_strategy"]
    categorical_strategy = preprocessing_cfg["categorical_impute_strategy"]

    # Separate features from target
    target_col = "target"
    if target_col not in df.columns:
        # Fall back to last column as target
        target_col = df.columns[-1]
        logger.info("'target' column not found; using '%s' as target.", target_col)

    logger.info("Separating features from target column '%s'.", target_col)
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Detect column types
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    logger.info(
        "Detected %d numeric columns and %d categorical columns.",
        len(numeric_cols), len(categorical_cols),
    )

    # Build sub-pipelines
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy=numeric_strategy)),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy=categorical_strategy)),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    transformers = []
    if numeric_cols:
        transformers.append(("numeric", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("categorical", categorical_pipeline, categorical_cols))

    column_transformer = ColumnTransformer(transformers=transformers, remainder="drop")

    logger.info("Fitting ColumnTransformer on full dataset before split.")
    # We fit on the full X so the preprocessor is consistent, then transform splits
    # (train/test split happens on raw data; preprocessor is fit on X_train only to avoid leakage)

    # Train/test split on raw features
    logger.info(
        "Splitting dataset into train/test with test_size=%.2f, random_state=%d.",
        test_size, random_state,
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    logger.info("Fitting preprocessor on training data (%d rows).", len(X_train))
    column_transformer.fit(X_train)

    logger.info("Transforming training and test sets.")
    X_train_transformed = column_transformer.transform(X_train)
    X_test_transformed = column_transformer.transform(X_test)

    # Build output column names
    output_cols = _get_feature_names(column_transformer, numeric_cols, categorical_cols)

    train_df = pd.DataFrame(X_train_transformed, columns=output_cols)
    train_df[target_col] = y_train.reset_index(drop=True)

    test_df = pd.DataFrame(X_test_transformed, columns=output_cols)
    test_df[target_col] = y_test.reset_index(drop=True)

    logger.info(
        "Preprocessing complete. Train: %d rows, Test: %d rows, Features: %d.",
        len(train_df), len(test_df), len(output_cols),
    )

    return train_df, test_df, column_transformer


def _get_feature_names(
    column_transformer: ColumnTransformer,
    numeric_cols: list,
    categorical_cols: list,
) -> list:
    """Derive output feature names from a fitted ColumnTransformer.

    Args:
        column_transformer: A fitted ColumnTransformer instance.
        numeric_cols:       List of numeric column names passed to the transformer.
        categorical_cols:   List of categorical column names passed to the transformer.

    Returns:
        Ordered list of output feature name strings.
    """
    feature_names = []
    for name, transformer, cols in column_transformer.transformers_:
        if name == "numeric":
            feature_names.extend(cols)
        elif name == "categorical":
            encoder = transformer.named_steps["encoder"]
            feature_names.extend(encoder.get_feature_names_out(cols).tolist())
    return feature_names


# ---------------------------------------------------------------------------
# Task 2.3 — save_artifacts
# ---------------------------------------------------------------------------

def save_artifacts(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pipeline,
    params: dict,
) -> None:
    """Persist processed train/test CSVs and the serialized preprocessor to disk.

    Args:
        train_df:  Transformed training DataFrame (features + target).
        test_df:   Transformed test DataFrame (features + target).
        pipeline:  Fitted sklearn ColumnTransformer (preprocessor).
        params:    Full params dict loaded from params.yaml.
    """
    processed_dir = params["data"]["processed_dir"]
    preprocessor_path = params["preprocessing"]["preprocessor_path"]

    # Ensure output directories exist
    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    Path(preprocessor_path).parent.mkdir(parents=True, exist_ok=True)

    train_path = os.path.join(processed_dir, "train_processed.csv")
    test_path = os.path.join(processed_dir, "test_processed.csv")

    logger.info("Saving processed training data to %s (%d rows).", train_path, len(train_df))
    train_df.to_csv(train_path, index=False)

    logger.info("Saving processed test data to %s (%d rows).", test_path, len(test_df))
    test_df.to_csv(test_path, index=False)

    logger.info("Serializing fitted preprocessor to %s.", preprocessor_path)
    joblib.dump(pipeline, preprocessor_path)

    logger.info("All artifacts saved successfully.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import yaml

    params_path = os.path.join(os.path.dirname(__file__), "..", "params.yaml")
    with open(params_path, "r") as f:
        params = yaml.safe_load(f)

    logger.info("=== Starting data preprocessing pipeline ===")

    df = load_or_generate_data(params)
    train_df, test_df, fitted_pipeline = preprocess(df, params)
    save_artifacts(train_df, test_df, fitted_pipeline, params)

    logger.info("=== Data preprocessing pipeline complete ===")
