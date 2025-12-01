import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import os

# 1. LOAD PRE-PROCESSED DATA
DATA_DIR = 'processed_data'
print(" Loading Pre-processed Data for Logistic Regression")

try:
    X_train_scaled = pd.read_csv(os.path.join(DATA_DIR, 'X_train_scaled.csv'))
    X_test_scaled = pd.read_csv(os.path.join(DATA_DIR, 'X_test_scaled.csv'))
    # .squeeze() converts the loaded DataFrame (which is one column) back into a Series
    y_train = pd.read_csv(os.path.join(DATA_DIR, 'y_train.csv')).squeeze()
    y_test = pd.read_csv(os.path.join(DATA_DIR, 'y_test.csv')).squeeze()
except FileNotFoundError:
    print("\n ERROR: Processed data not found!")
    print(" Run 'preprocess.py' first to generate the data files.")
    exit()

print("Data loaded successfully.")

# 2. MODELLING & EVALUATION

# MODEL 1: LOGISTIC REGRESSION (Baseline)
print("\n Training Model 1: Logistic Regression ")
log_reg = LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)
log_reg.fit(X_train_scaled, y_train)

print("Training finished! Predicting on test set")
y_pred_log_reg = log_reg.predict(X_test_scaled)

print("\n MODEL 1 RESULTS (Logistic Regression)")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_log_reg))
print("\nClassification Report (Model 1):")
print(classification_report(y_test, y_pred_log_reg, target_names=['Healthy (0)', 'Diabetes (1)']))
