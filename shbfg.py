import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("student_performance.csv")

trend = df.groupby('study_hours_per_week')['final_score'].mean()

plt.figure()
trend.plot(kind='line')
plt.title("Study Hours vs Average Final Score")
plt.xlabel("Study Hours per Week")
plt.ylabel("Average Final Score")
plt.show()
