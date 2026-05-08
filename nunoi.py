import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("student_performance.csv")

correlation = df[['age', 'study_hours_per_week', 'attendance_rate', 'previous_score', 'final_score']].corr()

plt.figure()
sns.heatmap(correlation, annot=True)
plt.title("Correlation Heatmap")
plt.show()
