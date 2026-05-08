import pandas as pd

df = pd.read_csv("student_performance.csv")

print("First 5 Rows of Dataset:")
print(df.head())

print("\nLast 5 Rows of Dataset:")
print(df.tail())

print("\nDataset Information:")
df.info()

print("\nColumn Names:")
print(df.columns)

print("\nShape of Dataset:")
print(df.shape)

print("\nMissing Values in Each Column:")
print(df.isnull().sum())

print("\nSummary Statistics:")
print(df.describe())
