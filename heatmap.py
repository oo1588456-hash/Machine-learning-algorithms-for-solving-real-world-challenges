import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load data
filename = 'diabetes_binary_health_indicators_BRFSS2015.csv'
df = pd.read_csv(filename)

# Generate Heatmap
plt.figure(figsize=(12, 10))
# Sampling 10k rows for speed
sns.heatmap(df.sample(n=10000, random_state=42).corr(), annot=False, cmap='coolwarm')
plt.title("Feature Correlation Matrix")
plt.tight_layout()
plt.show()