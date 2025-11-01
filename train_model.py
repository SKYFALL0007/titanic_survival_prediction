import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os

# Load the dataset
train_data = pd.read_csv("data/train.csv")
print("✅ Dataset loaded successfully.")

# Select useful features
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

# Handle missing values
train_data["Age"].fillna(train_data["Age"].median(), inplace=True)
train_data["Embarked"].fillna(train_data["Embarked"].mode()[0], inplace=True)

# Convert categorical variables
train_data["Sex"] = train_data["Sex"].map({"male": 0, "female": 1})
train_data = pd.get_dummies(train_data, columns=["Embarked"], drop_first=True)

# Prepare data
X = train_data[["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked_Q", "Embarked_S"]]
y = train_data["Survived"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print(f"✅ Model trained successfully. Accuracy: {accuracy_score(y_test, y_pred):.2f}")

# Save model
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/titanic_model.pkl")
print("💾 Model saved as models/titanic_model.pkl")