import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("student_performance.csv")

trend = df.groupby('study_hours_per_week')['final_score'].mean()

plt.figure()
trend.plot(kind='line')
plt.title("Trend of Final Score vs Study Hours")
plt.xlabel("Study Hours per Week")
plt.ylabel("Average Final Score")
plt.show()
