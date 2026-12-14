
import pandas as pd

# Step 1: Load the original dataset
df = pd.read_csv("tmdb_5000_movies.csv")

print("Original number of movies:", len(df))

# Step 2: Check for duplicate records
print("Duplicate rows:", df.duplicated().sum())

# Step 3: Remove duplicate rows
df = df.drop_duplicates()

# Step 4: Remove movies with missing important values
df = df.dropna(subset=["release_date", "runtime"])

# Step 5: Keep movies with positive budget and revenue
df = df[(df["budget"] > 0) & (df["revenue"] > 0)]

# Step 6: Save the cleaned dataset
df.to_csv("cleaned_movies.csv", index=False)

# Step 7: Display results
print("\nCleaning completed!")
print("Movies remaining:", len(df))
print("Number of columns:", len(df.columns))
print("\nFirst five cleaned movies:")
print(df[["title", "budget", "revenue", "runtime"]].head())

print("\nSaved as cleaned_movies.csv")
