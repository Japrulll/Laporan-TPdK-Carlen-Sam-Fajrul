import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def require_features(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3 or not len(values) or not np.isfinite(values).all():
        raise ValueError('Fitur diagnostik harus finite dan berbentuk (n, 3).')
    return values

def fit_classifier(train_features, train_labels):
    features = require_features(train_features)
    labels = np.asarray(train_labels)
    if labels.shape != (len(features),) or set(labels.tolist()) != {0, 1}:
        raise ValueError('Training harus mempunyai label real dan fake yang sesuai.')
    classifier = Pipeline([
        ('scale', StandardScaler()),
        ('classifier', LogisticRegression(C=1.0, class_weight='balanced', solver='lbfgs',
                                          max_iter=1000, random_state=42)),
    ])
    classifier.fit(features, labels)
    if classifier.named_steps['classifier'].n_iter_.max() >= 1000:
        raise RuntimeError('Classifier belum konvergen; evaluasi dihentikan.')
    return classifier

def fake_probabilities(classifier, features):
    values = classifier.predict_proba(require_features(features))
    fake_index = list(classifier.classes_).index(1)
    scores = values[:, fake_index]
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('Skor classifier tidak sah.')
    return scores

def select_threshold(validation_labels, validation_scores):
    labels = np.asarray(validation_labels)
    scores = np.asarray(validation_scores)
    if labels.shape != scores.shape or not np.isfinite(scores).all() or set(labels.tolist()) != {0, 1}:
        raise ValueError('Label/skor validation tidak sah.')
    thresholds = np.linspace(0.05, 0.95, 91)
    qualities = [f1_score(labels, scores > value, average='macro', zero_division=0)
                 for value in thresholds]
    return float(thresholds[np.argmax(qualities)])
