
import joblib
import pandas as pd

# Load the saved model pipeline
model = joblib.load("random_forest_model.pkl")

# Example movie input
movie = pd.DataFrame([{
    "budget": 100000000,
    "runtime": 120,
    "release_month": 6,
    "main_genre": "Adventure"
}])

# Predict revenue
predicted_revenue = model.predict(movie)[0]

print(f"Predicted movie revenue: ${predicted_revenue:,.2f}")
