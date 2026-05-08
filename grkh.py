import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("student_performance.csv")

top_groups = df.groupby('parent_education')['final_score'].mean().sort_values(ascending=False)

plt.figure()
top_groups.plot(kind='bar')
plt.title("Average Final Score by Parent Education")
plt.xlabel("Parent Education")
plt.ylabel("Average Final Score")
plt.show()
