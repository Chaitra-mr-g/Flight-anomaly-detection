

from sklearn.ensemble import IsolationForest, RandomForestClassifier
import joblib

def train_isolation_forest(data):
    model = IsolationForest(contamination=0.2, random_state=42)
    model.fit(data)
    return model

def train_random_forest(X, y):
    model = RandomForestClassifier()
    model.fit(X, y)
    return model

def save_model(model, path):
    joblib.dump(model, path)