from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os
import numpy as np

def evaluate_model(model, X_test, y_test, class_names=None):
    """Evaluate model performance"""
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    print(f"📊 Test Accuracy: {accuracy:.4f}")
    print("\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names))
    
    return y_pred, accuracy

def plot_confusion_matrix(y_test, y_pred, title='Confusion Matrix', class_names=None):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    
    # Save plot
    os.makedirs('reports/figures', exist_ok=True)
    filename = f'reports/figures/confusion_{title.lower().replace(" ", "_")}.png'
    plt.savefig(filename)
    plt.close()
    print(f"💾 Confusion matrix saved to {filename}")

def plot_feature_importance(model, feature_names):
    """Plot feature importance for logistic regression"""
    if hasattr(model, 'coef_'):
        coef = model.coef_
        plt.figure(figsize=(10, 6))
        for i, class_name in enumerate(['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']):
            plt.barh(feature_names, coef[i], label=class_name, alpha=0.7)
        plt.xlabel('Coefficient Value')
        plt.title('Feature Importance by Class')
        plt.legend()
        plt.tight_layout()
        
        os.makedirs('reports/figures', exist_ok=True)
        plt.savefig('reports/figures/feature_importance.png')
        plt.close()