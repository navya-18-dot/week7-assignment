
"""
task7.py

House Prices (Kaggle) - Feature Engineering and Model Selection

Features:
- Data cleaning
- Missing value handling
- Feature engineering
- One-hot encoding
- Feature selection
- Model comparison
- Cross-validation
- Feature importance analysis
- Save predictions

Usage:

python task7.py --train train.csv
python task7.py --train train.csv --test test.csv
python task7.py --train train.csv --top-features 30

Required:
pip install pandas numpy scikit-learn matplotlib seaborn
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    cross_val_score
)

from sklearn.impute import SimpleImputer

from sklearn.pipeline import Pipeline

from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import mutual_info_regression

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")


# ==========================================================
# LOAD DATA
# ==========================================================

def load_data(path):
    return pd.read_csv(path)


# ==========================================================
# FEATURE ENGINEERING
# ==========================================================

def engineer_features(df):
    df = df.copy()

    if {"YrSold", "YearBuilt"}.issubset(df.columns):
        df["HouseAge"] = df["YrSold"] - df["YearBuilt"]

    if {"YrSold", "YearRemodAdd"}.issubset(df.columns):
        df["RemodelAge"] = df["YrSold"] - df["YearRemodAdd"]

    if {
        "FullBath",
        "HalfBath",
        "BsmtFullBath",
        "BsmtHalfBath",
    }.issubset(df.columns):

        df["TotalBathrooms"] = (
            df["FullBath"]
            + 0.5 * df["HalfBath"]
            + df["BsmtFullBath"]
            + 0.5 * df["BsmtHalfBath"]
        )

    if {
        "TotalBsmtSF",
        "1stFlrSF",
        "2ndFlrSF",
    }.issubset(df.columns):

        df["TotalSF"] = (
            df["TotalBsmtSF"]
            + df["1stFlrSF"]
            + df["2ndFlrSF"]
        )

    if "GarageArea" in df.columns:
        df["HasGarage"] = (
            df["GarageArea"] > 0
        ).astype(int)

    if "Fireplaces" in df.columns:
        df["HasFireplace"] = (
            df["Fireplaces"] > 0
        ).astype(int)

    if {"OverallQual", "OverallCond"}.issubset(df.columns):
        df["OverallScore"] = (
            df["OverallQual"] *
            df["OverallCond"]
        )

    if {"GrLivArea", "TotRmsAbvGrd"}.issubset(df.columns):
        df["AvgRoomSize"] = (
            df["GrLivArea"] /
            (df["TotRmsAbvGrd"] + 1)
        )

    return df


# ==========================================================
# CLEAN DATA
# ==========================================================

def clean_data(df):
    df = df.copy()

    numeric_cols = df.select_dtypes(
        include=np.number
    ).columns

    categorical_cols = df.select_dtypes(
        exclude=np.number
    ).columns

    for col in numeric_cols:
        median = df[col].median()
        df[col] = df[col].fillna(median)

    for col in categorical_cols:
        df[col] = df[col].fillna("Unknown")

    return df


# ==========================================================
# ENCODE
# ==========================================================

def encode_data(df):
    return pd.get_dummies(
        df,
        drop_first=True
    )


# ==========================================================
# FEATURE SELECTION
# ==========================================================

def select_features(X, y, k=30):

    k = min(k, X.shape[1])

    selector = SelectKBest(
        score_func=mutual_info_regression,
        k=k
    )

    X_new = selector.fit_transform(X, y)

    selected_columns = (
        X.columns[selector.get_support()]
    )

    X_new = pd.DataFrame(
        X_new,
        columns=selected_columns,
        index=X.index
    )

    return X_new, selected_columns


# ==========================================================
# EVALUATION
# ==========================================================

def evaluate_model(
    model,
    X_train,
    X_test,
    y_train,
    y_test
):

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            preds
        )
    )

    mae = mean_absolute_error(
        y_test,
        preds
    )

    r2 = r2_score(
        y_test,
        preds
    )

    cv_score = np.mean(
        cross_val_score(
            model,
            X_train,
            y_train,
            scoring="neg_root_mean_squared_error",
            cv=5
        )
    )

    return {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "CV_RMSE": abs(cv_score)
    }


# ==========================================================
# FEATURE IMPORTANCE
# ==========================================================

def feature_importance(X, y):

    model = RandomForestRegressor(
        n_estimators=300,
        random_state=42
    )

    model.fit(X, y)

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    })

    importance = (
        importance
        .sort_values(
            "Importance",
            ascending=False
        )
    )

    return importance


# ==========================================================
# MAIN
# ==========================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train",
        required=True,
        help="Path to train.csv"
    )

    parser.add_argument(
        "--test",
        help="Path to test.csv"
    )

    parser.add_argument(
        "--top-features",
        type=int,
        default=30
    )

    args = parser.parse_args()

    print("=" * 70)
    print("HOUSE PRICE PREDICTION PROJECT")
    print("=" * 70)

    train_df = load_data(args.train)

    print("\nDataset Shape:")
    print(train_df.shape)

    train_df = engineer_features(
        train_df
    )

    train_df = clean_data(
        train_df
    )

    if "SalePrice" not in train_df.columns:
        raise ValueError(
            "Target column SalePrice not found."
        )

    y = train_df["SalePrice"]

    X = train_df.drop(
        columns=["SalePrice"]
    )

    X = encode_data(X)

    print("\nFeature Count After Encoding:")
    print(X.shape[1])

    X_selected, selected_features = (
        select_features(
            X,
            y,
            args.top_features
        )
    )

    print(
        f"\nTop {len(selected_features)} Features Selected:"
    )

    for col in selected_features:
        print(col)

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X_selected,
            y,
            test_size=0.2,
            random_state=42
        )
    )

    models = {
        "LinearRegression":
            LinearRegression(),

        "Ridge":
            Ridge(alpha=1.0),

        "Lasso":
            Lasso(alpha=0.001),

        "RandomForest":
            RandomForestRegressor(
                n_estimators=300,
                random_state=42
            ),

        "GradientBoosting":
            GradientBoostingRegressor(
                random_state=42
            )
    }

    print("\n")
    print("=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)

    results = []

    for name, model in models.items():

        metrics = evaluate_model(
            model,
            X_train,
            X_test,
            y_train,
            y_test
        )

        row = {
            "Model": name,
            **metrics
        }

        results.append(row)

        print(f"\n{name}")

        print(
            f"RMSE      : {metrics['RMSE']:.2f}"
        )

        print(
            f"MAE       : {metrics['MAE']:.2f}"
        )

        print(
            f"R2        : {metrics['R2']:.4f}"
        )

        print(
            f"CV RMSE   : {metrics['CV_RMSE']:.2f}"
        )

    results_df = pd.DataFrame(
        results
    )

    best_model = results_df.sort_values(
        "CV_RMSE"
    ).iloc[0]

    print("\n")
    print("=" * 70)
    print("BEST MODEL")
    print("=" * 70)

    print(best_model)

    print("\n")
    print("=" * 70)
    print("TOP FEATURE IMPORTANCE")
    print("=" * 70)

    importance = feature_importance(
        X_selected,
        y
    )

    print(
        importance.head(20).to_string(
            index=False
        )
    )

    if args.test:

        test_df = load_data(
            args.test
        )

        test_ids = (
            test_df["Id"]
            if "Id" in test_df.columns
            else None
        )

        test_df = engineer_features(
            test_df
        )

        test_df = clean_data(
            test_df
        )

        test_df = encode_data(
            test_df
        )

        test_df = test_df.reindex(
            columns=X.columns,
            fill_value=0
        )

        test_df = test_df[
            selected_features
        ]

        final_model = GradientBoostingRegressor(
            random_state=42
        )

        final_model.fit(
            X_selected,
            y
        )

        preds = final_model.predict(
            test_df
        )

        submission = pd.DataFrame({
            "Id": test_ids,
            "SalePrice": preds
        })

        submission.to_csv(
            "submission.csv",
            index=False
        )

        print(
            "\nsubmission.csv created successfully."
        )


if __name__ == "__main__":
    main()
