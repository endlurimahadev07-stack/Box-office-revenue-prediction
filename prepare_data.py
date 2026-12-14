
import pandas as pd
import ast

# Load cleaned movie data
df = pd.read_csv("cleaned_movies.csv")

# Convert release date into a date format
df["release_date"] = pd.to_datetime(
    df["release_date"], errors="coerce"
)

# Extract release month
df["release_month"] = df["release_date"].dt.month

# Extract the first genre from the genre data
def get_main_genre(value):
    try:
        genres = ast.literal_eval(value)
        if genres:
            return genres[0]["name"]
        return "Unknown"
    except (ValueError, TypeError, SyntaxError):
        return "Unknown"

df["main_genre"] = df["genres"].apply(get_main_genre)

# Select the columns needed for our first model
model_data = df[
    ["title", "budget", "runtime",
     "release_month", "main_genre", "revenue"]
].copy()

# Remove rows missing required values
model_data = model_data.dropna(
    subset=["budget", "runtime", "release_month", "revenue"]
)

# Save the prepared dataset
model_data.to_csv("prepared_movies.csv", index=False)

print("Data preparation completed!")
print("Number of movies:", len(model_data))
print("\nPrepared data:")
print(model_data.head())

print("\nGenres available:")
print(model_data["main_genre"].value_counts().head(10))

print("\nSaved as prepared_movies.csv")
