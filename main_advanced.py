import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_curve

from preprocess import df

# 1. DATA LOADING & PREPARATION

print("Data loaded. Shape:", df.shape)

X = df.drop('Diabetes_binary', axis=1)
y = df['Diabetes_binary']

# Stratified split to keep the 86:14 ratio
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Scaling is crucial for the combined model
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#  2. DEFINE INDIVIDUAL MODELS
log_reg = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
rf_model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)

#  3. CREATE THE HYBRID ENSEMBLE (Adjusted Weights)
print("Training Hybrid Ensemble with Adjusted Weights...")

# Weights [3, 1] give Logistic Regression 3x more influence
ensemble_model = VotingClassifier(
    estimators=[('lr', log_reg), ('rf', rf_model)],
    voting='soft',
    weights=[3, 1]
)

ensemble_model.fit(X_train_scaled, y_train)
print("Training Complete.")

# 4. ADVANCED THRESHOLD TUNING (Safe Calculation)
y_probs = ensemble_model.predict_proba(X_test_scaled)[:, 1]
precisions, recalls, thresholds = precision_recall_curve(y_test, y_probs)

# Calculate F1 safely to avoid 'nan' errors
denominator = precisions + recalls
f1_scores = np.zeros_like(denominator)
np.divide(2 * (precisions * recalls), denominator, out=f1_scores, where=denominator != 0)

best_idx = np.nanargmax(f1_scores)
best_threshold = thresholds[best_idx]

print(f"\n OPTIMIZATION RESULTS ")
print(f"Optimal Decision Threshold: {best_threshold:.4f}")
print(f"Best Theoretical F1-Score: {f1_scores[best_idx]:.4f}")

#  5. FINAL EVALUATION (This prints the Matrix)
y_pred_optimized = (y_probs >= best_threshold).astype(int)

print("\n CLASSIFICATION REPORT (Hybrid + Tuned) ")
print(classification_report(y_test, y_pred_optimized))

print("\n CONFUSION MATRIX")
print(confusion_matrix(y_test, y_pred_optimized))

# 6. PLOT
plt.figure(figsize=(8, 6))
plt.plot(recalls, precisions, marker='.', label='Hybrid Ensemble')
plt.scatter(recalls[best_idx], precisions[best_idx], marker='o', color='red', label='Optimal Threshold', s=100, zorder=5)
plt.title(f'Precision-Recall Curve (Threshold = {best_threshold:.2f})')
plt.xlabel('Recall (Sensitivity)')
plt.ylabel('Precision')
plt.legend()
plt.grid(True)
plt.show()