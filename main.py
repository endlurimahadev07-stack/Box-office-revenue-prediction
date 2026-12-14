
import pandas as pd

print("Box Office Revenue Prediction")
print("Loading movie datasets...")

movies = pd.read_csv("tmdb_5000_movies.csv")
credits = pd.read_csv("tmdb_5000_credits.csv")

print("\nMovies dataset shape:", movies.shape)
print("Credits dataset shape:", credits.shape)

print("\nFirst five movies:")
print(movies[["title", "budget", "revenue"]].head())
