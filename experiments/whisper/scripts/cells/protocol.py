from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score, roc_auc_score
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


def score_summary(labels, scores, threshold):
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    if labels.shape != scores.shape or set(labels.tolist()) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError('Evaluasi memerlukan dua kelas dan skor finite yang sejajar.')
    prediction = (scores > threshold).astype(np.int64)
    report = classification_report(labels, prediction, labels=[0, 1], target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    return {'count': len(labels), 'confusion_matrix': confusion_matrix(labels, prediction, labels=[0, 1]).tolist(),
            'accuracy': report['accuracy'], 'precision_fake': report['fake']['precision'],
            'recall_fake': report['fake']['recall'], 'f1_fake': report['fake']['f1-score'],
            'roc_auc': float(roc_auc_score(labels, scores)), 'classification_report': report,
            'prediction': prediction.tolist(), 'label': labels.tolist(), 'score_fake': scores.tolist()}


def evaluate_predictions(labels, scores, file_ids, threshold):
    labels, scores, file_ids = np.asarray(labels), np.asarray(scores), np.asarray(file_ids)
    if labels.shape != scores.shape or labels.shape != file_ids.shape:
        raise ValueError('Label, skor, dan file_id harus sejajar.')
    files = np.unique(file_ids)
    if any(len(np.unique(labels[file_ids == item])) != 1 for item in files):
        raise ValueError('Label dalam satu file tidak konsisten.')
    file_scores = np.array([scores[file_ids == item].mean() for item in files])
    file_labels = np.array([labels[file_ids == item][0] for item in files])
    chunk = score_summary(labels, scores, threshold)
    file = score_summary(file_labels, file_scores, threshold)
    file['file_id'] = files.astype(int).tolist()
    return {'chunk': chunk, 'file': file, 'threshold': float(threshold), 'operator': '>'}


def cnn_reference_metrics(matrix, auc):
    tn, fp, fn, tp = np.asarray(matrix, dtype=int).ravel()
    return {'count': int(tn + fp + fn + tp), 'confusion_matrix': matrix,
            'accuracy': float((tn + tp) / (tn + fp + fn + tp)),
            'precision_fake': float(tp / (tp + fp)), 'recall_fake': float(tp / (tp + fn)),
            'f1_fake': float(2 * tp / (2 * tp + fp + fn)), 'roc_auc': float(auc)}
