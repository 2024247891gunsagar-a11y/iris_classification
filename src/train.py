import joblib
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from src.data_loader import load_data
from src.preprocessing import preprocess_data

def train_model(X_train, y_train):
    """Train Logistic Regression model"""
    model = LogisticRegression(
        max_iter=200,
        random_state=42,
        multi_class='multinomial',
        solver='lbfgs'
    )
    model.fit(X_train, y_train)
    return model

def save_model(model, scaler=None):
    """Save model and scaler to disk"""
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/iris_model.pkl')
    if scaler:
        joblib.dump(scaler, 'models/scaler.pkl')

def main():
    # Load and preprocess data
    X, y = load_data()
    X_train, X_test, y_train, y_test, X_train_scaled, X_test_scaled, scaler = preprocess_data(X, y)
    
    # Train model
    model = train_model(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"📊 Model Accuracy: {accuracy:.4f}")
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']))
    
    # Save model
    save_model(model, scaler)
    print("💾 Model saved successfully!")

if __name__ == "__main__":
    main()