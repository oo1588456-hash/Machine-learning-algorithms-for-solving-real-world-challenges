import pandas as pd
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix
import os

# 1. LOAD PRE-PROCESSED DATA
DATA_DIR = 'processed_data'
print("Loading Pre-processed Data for Linear SVM")

try:
    X_train_scaled = pd.read_csv(os.path.join(DATA_DIR, 'X_train_scaled.csv'))
    X_test_scaled = pd.read_csv(os.path.join(DATA_DIR, 'X_test_scaled.csv'))

    # .squeeze() converts the loaded DataFrame (which is one column) back into a Series
    y_train = pd.read_csv(os.path.join(DATA_DIR, 'y_train.csv')).squeeze()
    y_test = pd.read_csv(os.path.join(DATA_DIR, 'y_test.csv')).squeeze()
except FileNotFoundError:
    print("\n ERROR: Processed data not found!")
    print("Run 'preprocess.py' first to generate the data files.")
    exit()

print("Data loaded successfully.")

# 2. MODELLING & EVALUATION

# MODEL 3: LINEAR SVM (Support Vector Machine)
print("\n Training Model 3: Linear SVM ")
svm = LinearSVC(random_state=42, class_weight='balanced', max_iter=2000, dual=True)
svm.fit(X_train_scaled, y_train)

print("Training finished! Predicting on test set")
y_pred_svm = svm.predict(X_test_scaled)

print("\n MODEL 3 RESULTS (Linear SVM)")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_svm))
print("\nClassification Report (Model 3):")
print(classification_report(y_test, y_pred_svm, target_names=['Healthy (0)', 'Diabetes (1)']))
