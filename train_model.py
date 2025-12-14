# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
from pathlib import Path

Path("models").mkdir(exist_ok=True)

df = pd.read_csv("data/crowd_risk_data.csv")
X = df.drop("risk_level", axis=1)
y = df["risk_level"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

accuracy = model.score(X_test, y_test)
print("Test Accuracy:", round(accuracy * 100, 2), "%")

joblib.dump(model, "models/risk_model.pkl")
print("Saved model -> models/risk_model.pkl")
