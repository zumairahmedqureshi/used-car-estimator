import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

# 1. Load dataset & filter out flagged price outliers
df = pd.read_csv("data/used_cars.csv")
df = df.dropna(subset=["price_pkr"])
if "price_outlier_flag" in df.columns:
    df = df[df["price_outlier_flag"].isna() | (df["price_outlier_flag"] == False)]

# 2. Define features (X) and target (y)
num_cols = ["year", "mileage_km", "engine_cc"]
cat_cols = ["brand", "model", "fuel_type", "transmission", "city"]
features = num_cols + cat_cols

X = df[features]
y = df["price_pkr"]

# 3. Held-out Test Split (80% train, 20% untouched test set)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# 4. Preprocessing Pipelines (handles missing values, scaling, and encoding)
num_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", RobustScaler())
])

cat_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])

preprocessor = ColumnTransformer([
    ("num", num_pipeline, num_cols),
    ("cat", cat_pipeline, cat_cols)
])

# 5. Combine Preprocessing + Estimator into a single end-to-end Pipeline
base_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(random_state=42))
])

# Log-transform the target price to stabilize variance on skewed car prices
full_pipeline = TransformedTargetRegressor(
    regressor=base_pipeline,
    func=np.log1p,
    inverse_func=np.expm1
)

# 6. Cross-Validated Hyperparameter Search (tunes preprocessing + model together)
param_distributions = {
    "regressor__preprocessor__num__imputer__strategy": ["mean", "median"],
    "regressor__regressor__n_estimators": [100, 150],
    "regressor__regressor__max_depth": [12, 16, 20],
    "regressor__regressor__min_samples_split": [2, 5, 10]
}

search = RandomizedSearchCV(
    estimator=full_pipeline,
    param_distributions=param_distributions,
    n_iter=8,
    cv=5,
    scoring="neg_root_mean_squared_error",
    n_jobs=-1,
    random_state=42
)

print("Training and tuning pipeline with 5-fold CV (this takes ~20-40 seconds)...")
search.fit(X_train, y_train)
best_model = search.best_estimator_

print("\nBest Hyperparameters:")
for param, val in search.best_params_.items():
    print(f"  {param}: {val}")

# 7. Evaluate once on the Held-Out Test Set
y_pred = best_model.predict(X_test)
print("\n--- Held-Out Test Set Performance ---")
print(f"Test RMSE: PKR {root_mean_squared_error(y_test, y_pred):,.0f}")
print(f"Test MAE:  PKR {mean_absolute_error(y_test, y_pred):,.0f}")
print(f"Test R²:   {r2_score(y_test, y_pred):.4f}")

# 8. Save the entire trained pipeline (compressed for GitHub)
joblib.dump(best_model, "car_price_pipeline.joblib", compress=3)
print("\nSuccessfully saved model to car_price_pipeline.joblib")