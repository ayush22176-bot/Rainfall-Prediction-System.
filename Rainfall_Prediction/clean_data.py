
import pandas as pd

# Load dataset
data = pd.read_csv("rainfall.csv")

# Check missing values
print("Missing Values:")
print(data.isnull().sum())

# Remove duplicate rows
data = data.drop_duplicates()

# Fill missing numerical values
for column in data.select_dtypes(include="number").columns:
    data[column] = data[column].fillna(data[column].mean())

# Fill missing text values
for column in data.select_dtypes(include="object").columns:
    data[column] = data[column].fillna(data[column].mode()[0])

# Save cleaned dataset
data.to_csv("cleaned_rainfall.csv", index=False)

print("\nData Cleaning Completed!")
print("Cleaned Dataset Shape:", data.shape)

