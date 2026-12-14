
import pandas as pd

from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load the prepared dataset
df = pd.read_csv("prepared_movies.csv")

X = df[["budget", "runtime", "release_month", "main_genre"]]
y = df["revenue"]

preprocessor = ColumnTransformer([
    ("numeric", StandardScaler(),
     ["budget", "runtime", "release_month"]),
    ("genre", OneHotEncoder(handle_unknown="ignore"),
     ["main_genre"])
])

# Use the same split as the previous experiments
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    ))
])

print("Training XGBoost...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("\n===== XGBOOST RESULTS =====")
print(f"MAE: ${mae:,.2f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"R-squared: {r2:.4f}")

print("\nSample predictions:")
print(pd.DataFrame({
    "Actual Revenue": y_test.values[:10],
    "Predicted Revenue": predictions[:10].round(0)
}).to_string(index=False))
