

import pandas as pd

# Load the cleaned dataset
data = pd.read_csv("cleaned_rainfall.csv")

# Display actual column names
print("Column Names:")
print(data.columns.tolist())

# Display first 5 rows
print("\nFirst 5 Rows:")
print(data.head())

# Display dataset information
print("\nDataset Information:")
data.info()

# Display dataset shape
print("\nDataset Shape:")
print(data.shape)
