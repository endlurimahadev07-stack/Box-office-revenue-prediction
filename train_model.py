
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load prepared data
df = pd.read_csv("prepared_movies.csv")

# 2. Select input features (X) and target (y)
X = df[["budget", "runtime", "release_month", "main_genre"]]
y = df["revenue"]

# 3. Identify numeric and categorical columns
numeric_features = ["budget", "runtime", "release_month"]
categorical_features = ["main_genre"]

# 4. Prepare numeric and genre data
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_features),
        ("genre", OneHotEncoder(handle_unknown="ignore"),
         categorical_features)
    ]
)

# 5. Divide data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training movies:", len(X_train))
print("Testing movies:", len(X_test))

# 6. Build the machine learning pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# 7. Train the model
model.fit(X_train, y_train)

# 8. Predict revenue for test movies
predictions = model.predict(X_test)

# 9. Evaluate the model
mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5
r2 = r2_score(y_test, predictions)

print("\n===== MODEL RESULTS =====")
print(f"MAE: ${mae:,.2f}")
print(f"RMSE: ${rmse:,.2f}")
print(f"R-squared: {r2:.4f}")

# 10. Compare actual and predicted revenue
comparison = pd.DataFrame({
    "Actual Revenue": y_test.values,
    "Predicted Revenue": predictions.round(0)
})

print("\n===== SAMPLE PREDICTIONS =====")
print(comparison.head(10))

print("\nFirst model training and evaluation completed!")
