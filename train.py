import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

# ================= CREATE MODEL FOLDER =================
os.makedirs("model", exist_ok=True)

print("Loading data...")

# Load dataset
df = pd.read_csv("data/creditcard.csv")

# Split features and target
X = df.drop("Class", axis=1)
y = df["Class"]

print("Scaling data...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("Handling imbalance (SMOTE)...")
sm = SMOTE()
X_res, y_res = sm.fit_resample(X_scaled, y)

print("Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, test_size=0.2, random_state=42
)

print("Training model...")
model = RandomForestClassifier(n_estimators=50, random_state=42)
model.fit(X_train, y_train)

print("Evaluating model...")
y_pred = model.predict(X_test)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ================= SAVE MODEL =================
model_path = os.path.join("model", "fraud_model.pkl")
scaler_path = os.path.join("model", "scaler.pkl")

joblib.dump(model, model_path)
joblib.dump(scaler, scaler_path)

print("\n✅ Model saved successfully!")
print(f"Saved at: {model_path}")