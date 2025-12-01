import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import os

# 1. LOAD PRE-PROCESSED DATA
DATA_DIR = 'processed_data'
print("Loading Pre-processed Data for Random Forest")

try:
    X_train_scaled = pd.read_csv(os.path.join(DATA_DIR, 'X_train_scaled.csv'))
    X_test_scaled = pd.read_csv(os.path.join(DATA_DIR, 'X_test_scaled.csv'))
    # .squeeze() converts the loaded DataFrame back into a Series
    y_train = pd.read_csv(os.path.join(DATA_DIR, 'y_train.csv')).squeeze()
    y_test = pd.read_csv(os.path.join(DATA_DIR, 'y_test.csv')).squeeze()
except FileNotFoundError:
    print("\n ERROR: Processed data not found!")
    print("Run'preprocess.py' first to generate the data files.")
    exit()

print("Data loaded successfully.")

# 2. MODELLING & EVALUATION

# MODEL 2: RANDOM FOREST
print("\n Training Model 2: Random Forest ")
print("This model is more complex and will take longer, please wait")
rf = RandomForestClassifier(random_state=42, class_weight='balanced', n_estimators=100)
rf.fit(X_train_scaled, y_train)

print("Training finished! Predicting on test set")
y_pred_rf = rf.predict(X_test_scaled)

print("\n MODEL 2 RESULTS (Random Forest)")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))
print("\nClassification Report (Model 2):")
print(classification_report(y_test, y_pred_rf, target_names=['Healthy (0)', 'Diabetes (1)']))

print("\n SCRIPT FINISHED")