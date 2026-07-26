import numpy as np
import joblib

def predict_species(features, model):
    """
    Predict iris species from features
    
    Args:
        features: numpy array of shape (n_samples, 4)
        model: trained sklearn model
    
    Returns:
        tuple: (species_name, confidence_score, probabilities)
    """
    # Make prediction
    prediction = model.predict(features)
    probabilities = model.predict_proba(features)
    confidence = np.max(probabilities, axis=1)[0]
    
    # Map to species names
    species_map = {
        0: 'Iris-setosa',
        1: 'Iris-versicolor',
        2: 'Iris-virginica'
    }
    
    species_name = species_map[prediction[0]]
    return species_name, confidence, probabilities[0]

def load_model(model_path='models/iris_model.pkl'):
    """Load trained model from disk"""
    return joblib.load(model_path)

def load_scaler(scaler_path='models/scaler.pkl'):
    """Load scaler from disk"""
    return joblib.load(scaler_path)