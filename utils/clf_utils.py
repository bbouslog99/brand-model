import numpy as np
import torch
import xgboost as xgb
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


def fit_clf(x, y, model_type, rs=0, epochs=10, batch_size=64, hidden_layers=(256,), l2=1e-4):
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    if model_type == 'nn':
        model = MLPClassifier(hidden_layer_sizes=hidden_layers, alpha=l2, max_iter=epochs, batch_size=batch_size, random_state=rs)
    elif model_type == 'svm':
        model = SVC(random_state=rs)
    elif model_type == 'logistic':
        model = LogisticRegression(random_state=rs)
    elif model_type == 'naive_bayes':
        model = Pipeline([
            ('scaler', MinMaxScaler()),
            ('clf', MultinomialNB())
        ])
    elif model_type == 'randomforest':
        model = RandomForestClassifier(random_state=rs, n_jobs=-1)
    elif model_type == 'xgboost':
        model = xgb.XGBClassifier(random_state=rs, device='cuda' if torch.cuda.is_available() else 'cpu')
    else:
        raise ValueError(f'unknown model_type {model_type!r}')

    model.fit(x, y_encoded)
    return model, label_encoder


def pred_clf(model, label_encoder, x, batch_size=1000):
    preds, scores = [], []
    for start in range(0, x.shape[0], batch_size):
        xb = x[start:start + batch_size]
        S = model.predict_proba(xb) if hasattr(model, 'predict_proba') else model.decision_function(xb)
        best = S.argmax(axis=1)
        preds.append(best)
        scores.append(S[np.arange(len(best)), best])
    return label_encoder.inverse_transform(np.concatenate(preds)), np.concatenate(scores)
