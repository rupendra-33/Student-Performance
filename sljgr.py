import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("student_performance.csv")

category_scores = df.groupby('internet_access')['final_score'].mean()

plt.figure()
category_scores.plot(kind='bar')
plt.title("Average Final Score by Internet Access")
plt.xlabel("Internet Access")
plt.ylabel("Average Final Score")
plt.show()
