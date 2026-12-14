
import pandas as pd

# Load the movie dataset
movies = pd.read_csv("tmdb_5000_movies.csv")

print("===== DATASET INFORMATION =====")
print("Number of movies:", len(movies))
print("Number of columns:", len(movies.columns))

print("\n===== COLUMN NAMES =====")
print(movies.columns.tolist())

print("\n===== MISSING VALUES =====")
print(movies.isnull().sum())

print("\n===== DATA TYPES =====")
print(movies.dtypes)

print("\n===== BASIC STATISTICS =====")
print(movies[["budget", "revenue", "runtime"]].describe())
