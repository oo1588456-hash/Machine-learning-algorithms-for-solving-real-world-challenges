import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

# 1. SETUP & DATA LOADING
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

FILENAME = 'diabetes_binary_health_indicators_BRFSS2015.csv'
OUTPUT_DIR = 'processed_data'

try:
    print("Loading raw dataset")
    df = pd.read_csv(FILENAME)
    print(f"SUCCESS: Loaded '{FILENAME}'.")
except FileNotFoundError:
    print(f"\n ERROR: Could not find '{FILENAME}'  ")
    print("Please make sure the raw CSV file is in the same folder as this script.")
    exit()

# 2. PRE-PROCESSING: SPLIT & SCALE

print("\n Splitting Data into Training and Testing Sets")
X = df.drop('Diabetes_binary', axis=1)
y = df['Diabetes_binary']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training set shape: {X_train.shape}")
print(f"Testing set shape:  {X_test.shape}")

print("\n Scaling features (StandardScaler)")
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrames for saving
X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test_scaled_df = pd.DataFrame(X_test_scaled, columns=X.columns)

# 3. SAVE PROCESSED DATA

# Create the output directory if it doesn't exist
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"\nCreated directory: '{OUTPUT_DIR}'")

print("\n Saving processed data to CSV files")

# Define file paths
train_features_path = os.path.join(OUTPUT_DIR, 'X_train_scaled.csv')
test_features_path = os.path.join(OUTPUT_DIR, 'X_test_scaled.csv')
train_target_path = os.path.join(OUTPUT_DIR, 'y_train.csv')
test_target_path = os.path.join(OUTPUT_DIR, 'y_test.csv')

# Save the files
X_train_scaled_df.to_csv(train_features_path, index=False)
X_test_scaled_df.to_csv(test_features_path, index=False)
y_train.to_csv(train_target_path, index=False)
y_test.to_csv(test_target_path, index=False)

print(f"Successfully saved 4 files to the '{OUTPUT_DIR}' folder.")