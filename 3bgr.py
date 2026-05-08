import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("student_performance.csv")

plt.figure()
df['final_score'].plot(kind='hist', bins=10)
plt.title("Final Score Distribution")
plt.xlabel("Final Score")
plt.ylabel("Frequency")
plt.show()
