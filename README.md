# 🎬 Box Office Revenue Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)
![Machine Learning](https://img.shields.io/badge/Domain-Machine%20Learning-orange)
![Scikit Learn](https://img.shields.io/badge/Scikit--Learn-ML-F7931E?logo=scikitlearn)
![XGBoost](https://img.shields.io/badge/XGBoost-Regression-green)
![Status](https://img.shields.io/badge/Project-Completed-success)

## 📌 Project Overview

The **Box Office Revenue Prediction** project uses Machine Learning regression algorithms to estimate the box office revenue of movies based on selected movie characteristics.

The project uses the TMDB 5000 Movies dataset and analyzes factors such as production budget, runtime, release month, and movie genre to predict revenue.

Three machine learning algorithms are implemented and compared:

1. Linear Regression
2. Random Forest Regressor
3. XGBoost Regressor

The project covers the complete machine learning workflow, including data exploration, preprocessing, feature selection, model training, evaluation, feature importance analysis, and revenue prediction.

---

## 🎯 Project Objectives

- Analyze historical movie data.
- Understand the relationship between movie characteristics and revenue.
- Clean and preprocess raw movie datasets.
- Select relevant features for revenue prediction.
- Implement multiple regression algorithms.
- Compare model performance using evaluation metrics.
- Identify important features influencing model predictions.
- Predict revenue for a new movie using a trained model.

---

## 📂 Dataset

**Dataset:** TMDB 5000 Movies Dataset

The project uses two CSV files:

- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`

**Dataset statistics:**

| Description | Records |
|---|---:|
| Original movie records | 4,803 |
| Records after preprocessing | 3,229 |

The dataset contains information about movie budgets, revenues, genres, release dates, runtime, and other movie-related attributes.

---

## 🛠️ Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Matplotlib | Data visualization |
| Scikit-learn | Machine learning and preprocessing |
| XGBoost | Gradient boosting regression |
| Joblib | Saving and loading trained models |
| Jupyter Notebook | Project demonstration and analysis |

---

## 🧹 Data Preprocessing

Data preprocessing converts raw data into a suitable format for machine learning algorithms.

The following operations were performed:

### 1. Data Loading
Loaded the TMDB movies and credits datasets using Pandas.

### 2. Data Inspection
- Checked dataset dimensions.
- Examined column names and data types.
- Identified missing values.
- Inspected the dataset structure.

### 3. Data Cleaning
- Removed duplicate records.
- Removed records with missing release dates.
- Removed records with missing runtime.
- Removed records with zero or negative budget.
- Removed records with zero or negative revenue.

After cleaning, 3,229 movie records remained.

### 4. Feature Extraction
Extracted useful information from existing columns:

- `release_month`: Extracted from the movie release date.
- `main_genre`: Extracted from the movie genre information.

### 5. Encoding and Scaling
- **StandardScaler:** Standardized numerical features.
- **OneHotEncoder:** Converted categorical movie genres into numerical representations.

The preprocessing operations are integrated into the Scikit-learn model pipeline.

---

## 📊 Feature Selection

The following input features were selected for prediction:

| Feature | Description |
|---|---|
| Budget | Total production budget of the movie |
| Runtime | Duration of the movie in minutes |
| Release Month | Month in which the movie was released |
| Main Genre | Primary genre of the movie |

**Target variable:** `revenue`

The selected features are used to train the regression models and predict movie revenue.

---

## 🤖 Machine Learning Algorithms

### 1. Linear Regression
A supervised learning regression algorithm that models the relationship between input features and movie revenue.

### 2. Random Forest Regressor
An ensemble learning algorithm that combines multiple decision trees to produce a prediction. The implemented model uses 200 trees.

### 3. XGBoost Regressor
A gradient boosting algorithm that builds decision trees sequentially, with each new tree helping improve the previous model's predictions.

---

## 📈 Model Evaluation

The models are evaluated using three regression metrics.

### Mean Absolute Error (MAE)
Measures the average absolute difference between actual and predicted revenue.

### Root Mean Squared Error (RMSE)
Measures prediction error while penalizing larger errors more heavily.

### R² Score
Measures how much variation in the target variable is explained by the model.

### Model Comparison Results

| Algorithm | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | $82.99M | $160.08M | 0.4930 |
| Random Forest | $82.17M | $155.78M | 0.5199 |
| XGBoost | $82.61M | $157.18M | 0.5112 |

### Best Performing Model

**Random Forest Regressor**

- Highest R² score: 0.5199
- Lowest MAE among the three models.
- Lowest RMSE among the three models.

Based on these reported test-set results, Random Forest performed better than Linear Regression and XGBoost.

---

## ⭐ Feature Importance Analysis

Feature importance analysis was performed using a Random Forest model to understand which input features contributed most to its predictions.

The analysis indicated:

1. Budget – Highest importance.
2. Runtime – Second highest importance.
3. Release Month – Additional predictive importance.
4. Genre categories – Contributed to predictions.

The results suggest that movie budget is an important predictive feature in this dataset.

*Note: Feature importance indicates the model's reliance on features; it does not establish a causal relationship.*

---

## 💾 Model Saving and Prediction

The trained Random Forest pipeline is saved using Joblib.

**Model file:** `random_forest_model.pkl`

The saved model can be loaded and used to predict revenue for a new movie without training the model again.

Example:

```python
import joblib
import pandas as pd

model = joblib.load("random_forest_model.pkl")

new_movie = pd.DataFrame({
    "budget": [100000000],
    "runtime": [120],
    "release_month": [6],
    "main_genre": ["Adventure"]
})

prediction = model.predict(new_movie)

print("Predicted Movie Revenue:", prediction[0])
```

Example prediction from the project:

**Predicted revenue: approximately $201.25 million.**

This is an example model prediction, not a guarantee of actual box office revenue.

---

## 📁 Project Structure

```text
Box_Office_Revenue_Prediction/
│
├── tmdb_5000_movies.csv
├── tmdb_5000_credits.csv
│
├── main.py
├── explore_data.py
├── clean_data.py
├── prepare_data.py
├── compare_models.py
├── xgboost_model.py
├── feature_importance.py
├── plot_model_comparison.py
├── load_model.py
│
├── cleaned_movies.csv
├── prepared_movies.csv
├── model_comparison.csv
├── random_forest_model.pkl
│
├── mae_comparison.png
├── rmse_comparison.png
├── r2_comparison.png
├── feature_importance.png
│
├── Box_Office_Revenue_Prediction_Demo.ipynb
│
└── README.md
```

*This structure represents the main project files; include only files that are actually present in your repository.*

---

## 🚀 How to Run the Project

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Box-Office-Revenue-Prediction.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Box-Office-Revenue-Prediction
```

### Step 3: Install Required Libraries

```bash
pip install pandas numpy matplotlib scikit-learn xgboost joblib jupyter
```

### Step 4: Run Data Exploration

```bash
python explore_data.py
```

### Step 5: Perform Data Cleaning

```bash
python clean_data.py
```

### Step 6: Prepare the Dataset

```bash
python prepare_data.py
```

### Step 7: Compare Machine Learning Models

```bash
python compare_models.py
```

### Step 8: Train the XGBoost Model

```bash
python xgboost_model.py
```

### Step 9: Analyze Feature Importance

```bash
python feature_importance.py
```

### Step 10: Generate Model Comparison Graphs

```bash
python plot_model_comparison.py
```

### Step 11: Load the Saved Model

```bash
python load_model.py
```

### Step 12: Open the Jupyter Notebook

```bash
jupyter notebook
```

Open `Box_Office_Revenue_Prediction_Demo.ipynb` to explore the project demonstration.

---

## 📉 Project Results

The project successfully demonstrates the use of regression algorithms for movie revenue prediction.

Key outcomes:

- Processed 4,803 original records into 3,229 usable records.
- Implemented three regression algorithms.
- Compared model performance using MAE, RMSE, and R².
- Identified budget as the most influential feature in the Random Forest feature-importance analysis.
- Saved the trained Random Forest pipeline.
- Generated a sample movie revenue prediction.

---

## ⚠️ Limitations

- The model uses only four selected input features.
- Movie revenue is influenced by additional factors such as marketing, audience reception, competition, distribution, and release strategy.
- The dataset may contain historical patterns that do not fully represent current movie markets.
- The model's predictive performance is moderate, so predictions should be treated as estimates rather than guaranteed outcomes.

---

## 🔮 Future Improvements

- Include marketing and advertising expenditure.
- Analyze cast, director, and production company information.
- Include audience ratings and popularity.
- Perform hyperparameter tuning.
- Experiment with additional machine learning algorithms.
- Build an interactive web application for revenue prediction.
- Improve model performance through further feature engineering.

---

## 👨‍💻 Author

**Endluri Mahadev**

Computer Science and Engineering  
VIT-AP University

**Project:** Box Office Revenue Prediction Using Machine Learning

---

## 📜 Acknowledgement

The project uses the TMDB 5000 Movies dataset for academic and machine learning experimentation.

---

## ⭐ Support

If you find this project useful or interesting, consider giving the repository a ⭐ on GitHub.

Thank you for visiting!
