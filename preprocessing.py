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