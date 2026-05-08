import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv("student_performance.csv")

df = df.drop_duplicates()

df['parent_education'] = df['parent_education'].fillna(df['parent_education'].mode()[0])

X = df[['study_hours_per_week']]
y = df['final_score']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("Model Accuracy:", model.score(X_test, y_test))

plt.scatter(X_test, y_test)
plt.plot(X_test, predictions)
plt.title("Linear Regression (Study Hours vs Final Score)")
plt.xlabel("Study Hours")
plt.ylabel("Final Score")
plt.show()
