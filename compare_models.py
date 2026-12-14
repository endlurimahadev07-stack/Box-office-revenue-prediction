
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load prepared data
df = pd.read_csv("prepared_movies.csv")

X = df[["budget", "runtime", "release_month", "main_genre"]]
y = df["revenue"]

numeric_features = ["budget", "runtime", "release_month"]
categorical_features = ["main_genre"]


def make_preprocessor():
    return ColumnTransformer([
        ("numeric", StandardScaler(), numeric_features),
        ("genre", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ])


# Use the same split for both models
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )
}

results = []
trained_models = {}

for name, regressor in models.items():
    model = Pipeline([
        ("preprocessor", make_preprocessor()),
        ("regressor", regressor)
    ])

    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)

    # Store the complete fitted pipeline
    trained_models[name] = model

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })


# Compare model results
results_df = pd.DataFrame(results).sort_values("RMSE")

print("\n===== MODEL COMPARISON =====")
print(results_df.to_string(
    index=False,
    formatters={
        "MAE": lambda x: f"${x:,.0f}",
        "RMSE": lambda x: f"${x:,.0f}",
        "R2": lambda x: f"{x:.4f}"
    }
))

# Save comparison results
results_df.to_csv("model_comparison.csv", index=False)
print("\nResults saved to model_comparison.csv")

# Save the trained Random Forest pipeline
joblib.dump(
    trained_models["Random Forest"],
    "random_forest_model.pkl"
)
print("Random Forest pipeline saved to random_forest_model.pkl")
