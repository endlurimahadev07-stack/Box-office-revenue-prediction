
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

# Load your prepared dataset
df = pd.read_csv("prepared_movies.csv")

# Select the same features used in your existing model
features = ["budget", "runtime", "release_month", "main_genre"]
target = "revenue"

X = df[features].copy()
y = df[target]

# Convert genre text into numeric columns
X = pd.get_dummies(X, columns=["main_genre"], drop_first=True)

# Split the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Random Forest
model = RandomForestRegressor(
    n_estimators=200,
    min_samples_leaf=3,
    random_state=42
)
model.fit(X_train, y_train)

# Get feature importance
importance = pd.Series(
    model.feature_importances_,
    index=X_train.columns
).sort_values(ascending=False)

print("Top 10 Important Features:")
print(importance.head(10))

# Plot the top 10 features
top_features = importance.head(10).sort_values()

plt.figure(figsize=(10, 6))
top_features.plot(kind="barh")
plt.title("Random Forest - Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Movie Features")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=300)
plt.show()

print("Feature-importance graph saved as feature_importance.png")
