"""House price prediction: EDA + model comparison.

Models: Linear Regression vs Random Forest vs Gradient Boosting.
Metrics: MAE, RMSE, R^2 (test set, 20% hold-out), plus a residual check.

Run from the project root:
    python generate_data.py   # creates data/houses.csv
    python analyze.py

Outputs: figures/actual_vs_predicted.png, figures/residuals.png,
         figures/feature_importance.png, results/metrics.csv
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "houses.csv"
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)


def main():
    df = pd.read_csv(DATA)
    print(f"Rows: {len(df):,}, columns: {len(df.columns)}")
    print(f"Price: mean ${df['price'].mean():,.0f}, "
          f"median ${df['price'].median():,.0f}")
    print("\nMean price by location:")
    print(df.groupby("location")["price"].mean().round(0))
    print("\nCorrelation with price:")
    print(df.corr(numeric_only=True)["price"].sort_values(ascending=False).round(3))

    X = df.drop(columns=["house_id", "price"])
    y = df["price"]

    num_cols = [c for c in X.columns if c != "location"]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["location"]),
    ])

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42)

    rows = []
    preds = {}
    for name, model in models.items():
        pipe = Pipeline([("pre", pre), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        preds[name] = pred
        rows.append({
            "model": name,
            "mae": round(mean_absolute_error(y_test, pred), 2),
            "rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 2),
            "r2": round(r2_score(y_test, pred), 4),
        })

    metrics = pd.DataFrame(rows).set_index("model")
    print("\n=== Test-set metrics ===")
    print(metrics)
    metrics.to_csv(RES / "metrics.csv")

    best_name = metrics["rmse"].idxmin()
    best_pred = preds[best_name]
    print(f"\nBest model by RMSE: {best_name}")

    # Actual vs predicted (best model)
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, best_pred, alpha=0.35, s=12)
    lo, hi = min(y_test.min(), best_pred.min()), max(y_test.max(), best_pred.max())
    plt.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
    plt.xlabel("Actual price ($)")
    plt.ylabel("Predicted price ($)")
    plt.title(f"Actual vs predicted — {best_name} (test set)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "actual_vs_predicted.png", dpi=120)
    plt.close()

    # Residuals (best model)
    residuals = y_test - best_pred
    plt.figure(figsize=(7, 5))
    plt.scatter(best_pred, residuals, alpha=0.35, s=12)
    plt.axhline(0, color="r", linestyle="--")
    plt.xlabel("Predicted price ($)")
    plt.ylabel("Residual (actual - predicted, $)")
    plt.title(f"Residuals — {best_name} (test set)")
    plt.tight_layout()
    plt.savefig(FIG / "residuals.png", dpi=120)
    plt.close()
    print(f"Residuals: mean ${residuals.mean():,.0f}, "
          f"std ${residuals.std():,.0f} — no strong pattern vs predicted "
          f"value means the model is not systematically biased.")

    # Feature importance from the Random Forest.
    rf_pipe = Pipeline([("pre", pre),
                        ("model", RandomForestRegressor(
                            n_estimators=300, random_state=42, n_jobs=-1))])
    rf_pipe.fit(X_train, y_train)
    feature_names = rf_pipe.named_steps["pre"].get_feature_names_out()
    importances = rf_pipe.named_steps["model"].feature_importances_
    imp = (pd.Series(importances, index=feature_names)
           .sort_values(ascending=False))
    print("\nFeature importance (Random Forest):")
    print(imp.round(4))

    plt.figure(figsize=(8, 5))
    imp.sort_values().plot.barh()
    plt.xlabel("Importance")
    plt.title("Feature importance — Random Forest")
    plt.tight_layout()
    plt.savefig(FIG / "feature_importance.png", dpi=120)
    plt.close()
    print("\nSaved figures to figures/ and metrics to results/metrics.csv")


if __name__ == "__main__":
    main()
