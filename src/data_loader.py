from sklearn.datasets import load_iris
import pandas as pd

def load_data():
    """Load Iris dataset"""
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target, name='species')
    return X, y

def get_feature_names():
    """Get feature names"""
    return ['sepal length (cm)', 'sepal width (cm)', 
            'petal length (cm)', 'petal width (cm)']

def get_species_names():
    """Get species names"""
    return ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']