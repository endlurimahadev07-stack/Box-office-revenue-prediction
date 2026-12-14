
import matplotlib.pyplot as plt

# Model names
models = ["Linear Regression", "Random Forest", "XGBoost"]

# Results from your trained models, in millions of dollars
mae = [82.989, 82.168, 82.607]
rmse = [160.082, 155.784, 157.179]

# R-squared scores
r2 = [0.4930, 0.5199, 0.5112]


# Graph 1: MAE comparison
plt.figure(figsize=(8, 5))
plt.bar(models, mae)
plt.title("Model Comparison - MAE")
plt.xlabel("Machine Learning Models")
plt.ylabel("MAE (Millions of Dollars)")
plt.tight_layout()
plt.savefig("mae_comparison.png", dpi=300)
plt.show()


# Graph 2: RMSE comparison
plt.figure(figsize=(8, 5))
plt.bar(models, rmse)
plt.title("Model Comparison - RMSE")
plt.xlabel("Machine Learning Models")
plt.ylabel("RMSE (Millions of Dollars)")
plt.tight_layout()
plt.savefig("rmse_comparison.png", dpi=300)
plt.show()


# Graph 3: R-squared comparison
plt.figure(figsize=(8, 5))
plt.bar(models, r2)
plt.title("Model Comparison - R-squared Score")
plt.xlabel("Machine Learning Models")
plt.ylabel("R-squared Score")
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig("r2_comparison.png", dpi=300)
plt.show()

print("All three comparison graphs saved successfully.")
