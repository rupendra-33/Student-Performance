import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("student_performance.csv")

group_scores = df.groupby('gender')['final_score'].mean()

plt.figure()
group_scores.plot(kind='bar')
plt.title("Average Final Score by Gender")
plt.xlabel("Gender")
plt.ylabel("Average Final Score")
plt.show()
