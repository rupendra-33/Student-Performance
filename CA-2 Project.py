# 1. IMPORT LIBRARIES
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

# 2. LOAD DATA
df = pd.read_csv("student_performance.csv")
print("First 5 rows:\n", df.head())
print("\nDataset Info:\n")
print(df.info())

# 3. DATA CLEANING
print("\nMissing Values:\n", df.isnull().sum())

# Fill numeric missing values
df.fillna(df.mean(numeric_only=True), inplace=True)

# Fix dtype warning
for col in df.select_dtypes(include=['object', 'string']):
    df[col] = df[col].fillna(df[col].mode()[0])

# Remove duplicates
df.drop_duplicates(inplace=True)

# Remove ID column
if 'student_id' in df.columns:
    df.drop(columns=['student_id'], inplace=True)

# 4. NUMPY OPERATIONS

numeric_data = df.select_dtypes(include=np.number)
print("\nNumPy Mean:", np.mean(numeric_data.values))
print("NumPy Std:", np.std(numeric_data.values))

# 5. VISUALIZATIONS (8 UNIQUE)

# 1. Histogram
plt.figure()
sns.histplot(df['final_score'], kde=True)
plt.title("Distribution of Final Scores")
plt.xlabel("Final Score")
plt.ylabel("Frequency")
plt.show()

# 2. Boxplot
plt.figure()
sns.boxplot(x=df['final_score'])
plt.title("Boxplot of Final Scores (Outlier Detection)")
plt.xlabel("Final Score")
plt.show()

# 3. Scatter Plot
plt.figure()
plt.scatter(df['study_hours_per_week'], df['final_score'])
plt.xlabel("Study Hours per Week")
plt.ylabel("Final Score")
plt.title("Study Hours vs Final Score")
plt.show()

# 4. Line Plot
plt.figure()
plt.plot(df['final_score'])
plt.title("Trend of Final Scores Across Students")
plt.xlabel("Student Index")
plt.ylabel("Final Score")
plt.show()

# 5. Bar Plot
if 'gender' in df.columns:
    plt.figure()
    df['gender'].value_counts().plot(kind='bar')
    plt.title("Number of Students by Gender")
    plt.xlabel("Gender")
    plt.ylabel("Count")
    plt.show()

# 6. Count Plot
if 'passed' in df.columns:
    plt.figure()
    sns.countplot(x=df['passed'])
    plt.title("Pass vs Fail Distribution")
    plt.xlabel("Result")
    plt.ylabel("Count")
    plt.show()

# 7. Pie Chart
if 'internet_access' in df.columns:
    plt.figure()
    df['internet_access'].value_counts().plot(kind='pie', autopct='%1.1f%%')
    plt.title("Internet Access Distribution Among Students")
    plt.ylabel('')
    plt.show()

# 8. Heatmap
plt.figure()
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Correlation Between Numerical Features")
plt.show()

# 6. EDA
print("\nSummary Statistics:\n", df.describe())
print("\nCorrelation:\n", df.corr(numeric_only=True))
Q1 = numeric_data.quantile(0.25)
Q3 = numeric_data.quantile(0.75)
IQR = Q3 - Q1
outliers = ((numeric_data < (Q1 - 1.5*IQR)) | (numeric_data > (Q3 + 1.5*IQR)))
print("\nOutliers:\n", outliers.sum())

# 7. STATISTICAL ANALYSIS
col = 'final_score'

# Z-test
z = (df[col].mean()) / (df[col].std()/np.sqrt(len(df)))
print("\nZ-test:", z)

# T-test
t, p = stats.ttest_1samp(df[col], 0)
print("T-test:", t, p)

# Shapiro test
stat, p = stats.shapiro(df[col])
print("Shapiro Test:", stat, p)

# Chi-square
cat_cols = df.select_dtypes(include=['object', 'string']).columns
if len(cat_cols) >= 2:
    table = pd.crosstab(df[cat_cols[0]], df[cat_cols[1]])
    chi2, p, dof, exp = stats.chi2_contingency(table)
    print("Chi-square:", chi2, p)

# 8. MACHINE LEARNING

# Encode categorical data
le = LabelEncoder()
for col in df.select_dtypes(include=['object', 'string']):
    df[col] = le.fit_transform(df[col])

# Target
target = 'final_score'

X = df.drop(columns=[target])
y = df[target]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)

y_pred = lr.predict(X_test)

print("\nLinear Regression:")
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# 9. CLASSIFICATION
y_class = (y > y.mean()).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y_class, test_size=0.2)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nClassification Accuracy:", accuracy_score(y_test, y_pred))

# 10. A/B TESTING

group_A = df[target][:len(df)//2]
group_B = df[target][len(df)//2:]

t_stat, p_val = stats.ttest_ind(group_A, group_B)
print("\nA/B Test:", t_stat, p_val)
