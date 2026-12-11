"""
CodeAlpha Data Science Internship - Task 3: Car Price Prediction with Machine Learning
Performs data cleaning, feature engineering, EDA visualizations, regression model
comparison (Scikit-learn Pipelines + ColumnTransformer), evaluation, and model saving.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "car data.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
TARGET_COLUMN = "Selling_Price"

# Map common model names in Car_Name to manufacturer brand so brand goodwill is captured cleanly.
MODEL_TO_BRAND = {
    "ritz": "maruti",
    "sx4": "maruti",
    "ciaz": "maruti",
    "wagon": "maruti",
    "swift": "maruti",
    "vitara": "maruti",
    "s": "maruti",
    "alto": "maruti",
    "ertiga": "maruti",
    "dzire": "maruti",
    "ignis": "maruti",
    "800": "maruti",
    "baleno": "maruti",
    "omni": "maruti",
    "fortuner": "toyota",
    "innova": "toyota",
    "corolla": "toyota",
    "etios": "toyota",
    "camry": "toyota",
    "land": "toyota",
    "i20": "hyundai",
    "i10": "hyundai",
    "grand": "hyundai",
    "eon": "hyundai",
    "xcent": "hyundai",
    "elantra": "hyundai",
    "creta": "hyundai",
    "verna": "hyundai",
    "city": "honda",
    "amaze": "honda",
    "brio": "honda",
    "jazz": "honda",
    "civic": "honda",
}


def extract_brand(car_name: str) -> str:
    """Extract normalized manufacturer brand from Car_Name."""
    first_token = str(car_name).strip().lower().split()[0]
    return MODEL_TO_BRAND.get(first_token, first_token)


def load_and_clean_data(data_path: Path) -> pd.DataFrame:
    """Load dataset, inspect quality, and remove exact duplicate rows."""
    df = pd.read_csv(data_path)
    print("=" * 70)
    print("TASK 3: CAR PRICE PREDICTION WITH MACHINE LEARNING")
    print("=" * 70)
    print(f"Dataset path       : {data_path}")
    print(f"Original shape     : {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Missing values     : {int(df.isnull().sum().sum())}")
    dup_count = int(df.duplicated().sum())
    print(f"Duplicate rows     : {dup_count}")

    if dup_count > 0:
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"Shape after dedup  : {df.shape[0]} rows x {df.shape[1]} columns")

    return df


def engineer_features(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Create domain-driven, leak-free features for regression."""
    engineered = df.copy()
    reference_year = int(engineered["Year"].max()) + 1  # 2019 for max Year 2018 -> min age = 1
    engineered["Vehicle_Age"] = reference_year - engineered["Year"]
    engineered["Kms_Per_Year"] = engineered["Driven_kms"] / engineered["Vehicle_Age"]
    engineered["Brand"] = engineered["Car_Name"].apply(extract_brand)

    print("\nEngineered Features:")
    print(f"  - Vehicle_Age  (reference_year={reference_year} - Year, range: {engineered['Vehicle_Age'].min()}..{engineered['Vehicle_Age'].max()})")
    print("  - Kms_Per_Year (Driven_kms / Vehicle_Age)")
    print(f"  - Brand        (extracted from Car_Name, {engineered['Brand'].nunique()} unique brands)")
    print("\nNumeric summary:")
    print(engineered[["Selling_Price", "Present_Price", "Driven_kms", "Vehicle_Age", "Kms_Per_Year"]].describe().round(2).to_string())
    return engineered, reference_year


def generate_eda_plots(df: pd.DataFrame, output_dir: Path) -> None:
    """Generate and save exploratory data analysis charts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. 2x2 EDA relationships
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    # Distribution of Selling_Price
    axes[0, 0].hist(df[TARGET_COLUMN], bins=25, color="#4c78a8", edgecolor="white", alpha=0.85)
    axes[0, 0].set_title("Distribution of Selling Price (Lakhs)", fontweight="bold")
    axes[0, 0].set_xlabel("Selling_Price (INR Lakhs)")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.35)

    # Selling_Price vs Present_Price
    axes[0, 1].scatter(df["Present_Price"], df[TARGET_COLUMN], alpha=0.7, color="#f58518", edgecolors="white")
    axes[0, 1].set_title("Selling Price vs Present Price", fontweight="bold")
    axes[0, 1].set_xlabel("Present_Price (INR Lakhs)")
    axes[0, 1].set_ylabel("Selling_Price (INR Lakhs)")
    axes[0, 1].grid(True, linestyle="--", alpha=0.35)

    # Selling_Price vs Vehicle_Age
    axes[1, 0].scatter(df["Vehicle_Age"], df[TARGET_COLUMN], alpha=0.7, color="#54a24b", edgecolors="white")
    axes[1, 0].set_title("Selling Price vs Vehicle Age", fontweight="bold")
    axes[1, 0].set_xlabel("Vehicle_Age (Years)")
    axes[1, 0].set_ylabel("Selling_Price (INR Lakhs)")
    axes[1, 0].grid(True, linestyle="--", alpha=0.35)

    # Average Selling_Price by Fuel_Type & Transmission
    grouped = df.groupby(["Fuel_Type", "Transmission"])[TARGET_COLUMN].mean().unstack(fill_value=0)
    grouped.plot(kind="bar", ax=axes[1, 1], color=["#4c78a8", "#e45756"])
    axes[1, 1].set_title("Mean Selling Price by Fuel Type & Transmission", fontweight="bold")
    axes[1, 1].set_xlabel("Fuel Type")
    axes[1, 1].set_ylabel("Mean Selling_Price (INR Lakhs)")
    axes[1, 1].tick_params(axis="x", rotation=0)
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Car Price Dataset - Exploratory Data Analysis", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "eda_price_relationships.png", dpi=150)
    plt.close(fig)

    # 2. Correlation heatmap for numeric features
    num_cols = ["Selling_Price", "Present_Price", "Vehicle_Age", "Driven_kms", "Kms_Per_Year", "Owner"]
    corr = df[num_cols].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(num_cols)))
    ax.set_yticks(range(len(num_cols)))
    ax.set_xticklabels(num_cols, rotation=30, ha="right")
    ax.set_yticklabels(num_cols)
    for i in range(len(num_cols)):
        for j in range(len(num_cols)):
            val = corr.values[i, j]
            text_color = "white" if abs(val) > 0.6 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Numeric Feature Correlation Matrix", fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    """Create ColumnTransformer for scaling numeric and encoding categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5, sparse_output=False),
                categorical_features,
            ),
        ],
        remainder="drop",
    )


def get_feature_importance_df(pipeline: Pipeline) -> pd.DataFrame | None:
    """Extract feature importances or absolute coefficients from a fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    if isinstance(regressor, TransformedTargetRegressor):
        regressor = regressor.regressor_
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(regressor, "feature_importances_"):
        importances = regressor.feature_importances_
    elif hasattr(regressor, "coef_"):
        importances = np.abs(regressor.coef_)
    else:
        return None

    return (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def evaluate_models(df: pd.DataFrame, reference_year: int, output_dir: Path) -> dict:
    """Train and compare regression models, evaluate on hold-out test set, and save artifacts."""
    numeric_features = ["Present_Price", "Vehicle_Age", "Driven_kms", "Kms_Per_Year", "Owner"]
    categorical_features = ["Fuel_Type", "Selling_type", "Transmission", "Brand"]
    feature_cols = numeric_features + categorical_features

    X = df[feature_cols]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\nTrain samples: {len(X_train)} | Test samples: {len(X_test)}")

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    regressors = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=42),
        "Lasso Regression": Lasso(alpha=0.05, max_iter=5000, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=300, random_state=42),
        "Extra Trees": ExtraTreesRegressor(n_estimators=300, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42),
        "Log-Target GBR": TransformedTargetRegressor(
            regressor=GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
    }

    results: list[dict] = []
    fitted_pipelines: dict[str, Pipeline] = {}

    print("\nRegression Model Comparison (5-Fold CV R2 + Hold-out Test Set):")
    print("-" * 78)
    for name, reg in regressors.items():
        pipe = Pipeline([
            ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
            ("regressor", reg),
        ])
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2")
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        test_r2 = r2_score(y_test, y_pred)
        test_mae = mean_absolute_error(y_test, y_pred)
        test_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))

        fitted_pipelines[name] = pipe
        results.append({
            "model": name,
            "cv_mean_r2": round(float(cv_r2.mean()), 4),
            "cv_std_r2": round(float(cv_r2.std()), 4),
            "test_r2": round(float(test_r2), 4),
            "test_mae": round(float(test_mae), 4),
            "test_rmse": round(float(test_rmse), 4),
        })
        print(
            f"{name:20s} | CV R2: {cv_r2.mean():.4f} (+/- {cv_r2.std():.4f}) "
            f"| Test R2: {test_r2:.4f} | MAE: {test_mae:.4f} | RMSE: {test_rmse:.4f}"
        )

    results_df = pd.DataFrame(results).sort_values(
        by=["test_r2", "cv_mean_r2"],
        ascending=False,
    ).reset_index(drop=True)

    best_name = str(results_df.iloc[0]["model"])
    best_pipe = fitted_pipelines[best_name]
    best_pred = best_pipe.predict(X_test)
    residuals = y_test - best_pred

    print("\n" + "=" * 70)
    print(f"Best Model: {best_name}")
    print(
        f"Test R2: {results_df.iloc[0]['test_r2']:.4f} | "
        f"MAE: {results_df.iloc[0]['test_mae']:.4f} Lakhs | "
        f"RMSE: {results_df.iloc[0]['test_rmse']:.4f} Lakhs"
    )
    print("=" * 70)

    # 1. Model comparison chart (Test R2 & Test RMSE)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    y_pos = np.arange(len(results_df))
    axes[0].barh(y_pos, results_df["test_r2"], color="#4c78a8")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(results_df["model"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Test R² Score")
    axes[0].set_title("Model Comparison - Test R² (Higher is Better)", fontweight="bold")
    axes[0].grid(axis="x", linestyle="--", alpha=0.4)

    axes[1].barh(y_pos, results_df["test_rmse"], color="#e45756")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(results_df["model"])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Test RMSE (INR Lakhs)")
    axes[1].set_title("Model Comparison - Test RMSE (Lower is Better)", fontweight="bold")
    axes[1].grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Actual vs Predicted & Residuals plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_test, best_pred, alpha=0.8, color="#4c78a8", edgecolors="white")
    max_val = max(float(y_test.max()), float(best_pred.max()))
    axes[0].plot([0, max_val], [0, max_val], "r--", linewidth=1.5, label="Perfect Prediction")
    axes[0].set_xlabel("Actual Selling Price (Lakhs)")
    axes[0].set_ylabel("Predicted Selling Price (Lakhs)")
    axes[0].set_title(f"Actual vs Predicted ({best_name})", fontweight="bold")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.35)

    axes[1].scatter(best_pred, residuals, alpha=0.8, color="#54a24b", edgecolors="white")
    axes[1].axhline(0, color="red", linestyle="--", linewidth=1.5)
    axes[1].set_xlabel("Predicted Selling Price (Lakhs)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")
    axes[1].set_title(f"Residual Plot ({best_name})", fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_dir / "actual_vs_predicted.png", dpi=150)
    plt.close(fig)

    # 3. Top feature importances
    imp_df = get_feature_importance_df(best_pipe)
    top_features = []
    if imp_df is not None:
        top_imp = imp_df.head(10)
        top_features = [
            {"feature": str(r["feature"]), "importance": round(float(r["importance"]), 4)}
            for _, r in top_imp.iterrows()
        ]
        fig, ax = plt.subplots(figsize=(8.5, 5))
        ax.barh(top_imp["feature"][::-1], top_imp["importance"][::-1], color="#72b7b2")
        ax.set_xlabel("Importance")
        ax.set_title(f"Top Feature Importances ({best_name})", fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        fig.tight_layout()
        fig.savefig(output_dir / "feature_importance.png", dpi=150)
        plt.close(fig)

    # Persist best model pipeline
    joblib.dump(best_pipe, output_dir / "car_price_best_model.joblib")

    # Sample predictions on realistic unseen vehicles
    sample_cars_raw = [
        {"Car_Name": "swift", "Year": 2016, "Present_Price": 6.50, "Driven_kms": 28000, "Fuel_Type": "Petrol", "Selling_type": "Dealer", "Transmission": "Manual", "Owner": 0},
        {"Car_Name": "fortuner", "Year": 2015, "Present_Price": 35.00, "Driven_kms": 45000, "Fuel_Type": "Diesel", "Selling_type": "Dealer", "Transmission": "Automatic", "Owner": 0},
        {"Car_Name": "Royal Enfield Classic 350", "Year": 2017, "Present_Price": 1.47, "Driven_kms": 12000, "Fuel_Type": "Petrol", "Selling_type": "Individual", "Transmission": "Manual", "Owner": 0},
    ]
    sample_df = pd.DataFrame(sample_cars_raw)
    sample_df["Vehicle_Age"] = reference_year - sample_df["Year"]
    sample_df["Kms_Per_Year"] = sample_df["Driven_kms"] / sample_df["Vehicle_Age"]
    sample_df["Brand"] = sample_df["Car_Name"].apply(extract_brand)

    sample_preds = best_pipe.predict(sample_df[feature_cols])
    print("\nSample Price Predictions (INR Lakhs):")
    sample_results = []
    for raw, pred in zip(sample_cars_raw, sample_preds):
        pred_val = round(float(pred), 2)
        print(f"  {raw['Car_Name']} ({raw['Year']}, {raw['Fuel_Type']}, {raw['Driven_kms']} km) -> Predicted Selling Price: {pred_val:.2f} Lakhs")
        sample_results.append({"input": raw, "predicted_selling_price_lakhs": pred_val})

    summary = {
        "dataset_rows_after_dedup": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "reference_year": reference_year,
        "best_model": best_name,
        "models": results_df.to_dict(orient="records"),
        "top_features": top_features,
        "sample_predictions": sample_results,
    }
    (output_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    df = load_and_clean_data(DATA_PATH)
    df_eng, reference_year = engineer_features(df)
    generate_eda_plots(df_eng, OUTPUT_DIR)
    evaluate_models(df_eng, reference_year, OUTPUT_DIR)
    print(f"\nAll outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
