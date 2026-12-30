import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("dataset/original_dataset.csv")

# Display first five records
print(df.head())

# Dataset information
print(df.info())

# Dataset dimensions
print("Shape:", df.shape)

# Statistical summary
print(df.describe(include="all"))

# Check missing values
print(df.isnull().sum())

# Check duplicate records
print("Duplicates:", df.duplicated().sum())

# STEP 8: Handle missing values

print("\nMissing Values Before Treatment:")
print(df.isnull().sum())

# Handle missing values in numerical columns

for col in df.select_dtypes(include=np.number).columns:

    if df[col].isnull().any():

        median_value = df[col].median()

        if pd.notna(median_value):
            df[col] = df[col].fillna(median_value)

# Handle missing values in categorical columns

for col in df.select_dtypes(include=["object", "category"]).columns:

    if df[col].isnull().any():

        mode_value = df[col].mode()

        if not mode_value.empty:
            df[col] = df[col].fillna(mode_value[0])

print("\nMissing Values After Treatment:")
print(df.isnull().sum())

# STEP 9: Remove duplicate records

print("\nDuplicate Records Before Removal:")
print(df.duplicated().sum())

# Remove duplicate rows

df = df.drop_duplicates()

print("\nDuplicate Records After Removal:")
print(df.duplicated().sum())

print("\nDataset Shape After Duplicate Removal:")
print(df.shape)

# STEP 10: Categorical Encoding

categorical_columns = df.select_dtypes(
    include=["object", "category"]
).columns

print("\nCategorical Columns:")
print(list(categorical_columns))

# Apply One-Hot Encoding

df = pd.get_dummies(
    df,
    columns=categorical_columns,
    drop_first=True,
    dtype=int
)

print("\nDataset After Encoding:")
print(df.head())

print("\nUpdated Dataset Information:")
print(df.info())

# STEP 11: Feature Scaling using Min-Max Normalization

from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

# Select numerical columns

numeric_columns = df.select_dtypes(
    include=np.number
).columns

# Apply Min-Max Scaling

df[numeric_columns] = scaler.fit_transform(
    df[numeric_columns]
)

print("\nDataset After Normalization:")
print(df.head())

print("\nMinimum Values:")
print(df[numeric_columns].min())

print("\nMaximum Values:")
print(df[numeric_columns].max())

# STEP 12: Save Final Processed Dataset

df.to_csv(
    "dataset/processed_dataset.csv",
    index=False
)

print("\nPreprocessing Completed Successfully!")

print("Original Dataset Shape:", pd.read_csv(
    "dataset/original_dataset.csv"
).shape)

print("Final Processed Dataset Shape:", df.shape)

print("\nFinal Processed Dataset:")
print(df.head())