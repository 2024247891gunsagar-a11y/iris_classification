import os
import joblib
import numpy as np
import pandas as pd

def ensure_directories():
    """Create necessary directories if they don't exist"""
    directories = ['models', 'reports', 'reports/figures', 'static/images']
    for directory in directories:
        os.makedirs(directory, exist_ok=True)

def save_metrics(metrics, filename='reports/metrics.txt'):
    """Save metrics to file"""
    with open(filename, 'w') as f:
        for key, value in metrics.items():
            f.write(f"{key}: {value}\n")

def load_metrics(filename='reports/metrics.txt'):
    """Load metrics from file"""
    metrics = {}
    if os.path.exists(filename):
        with open(filename, 'r') as f:
            for line in f:
                if ': ' in line:
                    key, value = line.strip().split(': ', 1)
                    metrics[key] = value
    return metrics

def format_prediction_result(species, confidence, probabilities):
    """Format prediction result for display"""
    return {
        'species': species,
        'confidence': f"{confidence:.2f}%",
        'probabilities': {
            'Iris-setosa': f"{probabilities[0]*100:.2f}%",
            'Iris-versicolor': f"{probabilities[1]*100:.2f}%",
            'Iris-virginica': f"{probabilities[2]*100:.2f}%"
        }
    }