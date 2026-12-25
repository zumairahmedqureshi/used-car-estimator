import pandas as pd

df = pd.read_csv("data/used_cars.csv")
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nMissing values:\n", df.isnull().sum())
print("\nFirst 3 rows:\n", df.head(3))