import os
import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import recall_score, precision_score, roc_auc_score, confusion_matrix
DATA_DIR = 'processed_data'
MODEL_DIR = 'models'


def optimize_xgboost():
    if not os.path.exists(DATA_DIR):
        print('Error: Data not found.')
        return
    print('--- Loading Data ---')
    X_train = joblib.load(os.path.join(DATA_DIR, 'X_train.joblib'))
    y_train = joblib.load(os.path.join(DATA_DIR, 'y_train.joblib'))
    X_test = joblib.load(os.path.join(DATA_DIR, 'X_test.joblib'))
    y_test = joblib.load(os.path.join(DATA_DIR, 'y_test.joblib'))
    ratio = float(np.sum(y_train == 0)) / np.sum(y_train == 1)
    print(f'Imbalance Ratio (Neg/Pos): {ratio:.2f}')
    param_grid = {'scale_pos_weight': [ratio, ratio * 1.5, ratio * 0.8, 1],
        'max_depth': [3, 4, 5, 6, 8], 'n_estimators': [50, 100, 200],
        'learning_rate': [0.01, 0.05, 0.1, 0.2], 'subsample': [0.8, 0.9, 
        1.0], 'colsample_bytree': [0.8, 1.0]}
    xgb = XGBClassifier(use_label_encoder=False, eval_metric='logloss',
        random_state=42)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    print('\n--- Starting Randomized Search (Scoring: Recall) ---')
    search = RandomizedSearchCV(estimator=xgb, param_distributions=
        param_grid, n_iter=20, scoring='recall', cv=cv, verbose=1,
        random_state=42, n_jobs=-1)
    search.fit(X_train, y_train)
    best_model = search.best_estimator_
    print('\n--- Best Parameters ---')
    print(search.best_params_)
    print(f'Best CV Recall: {search.best_score_:.4f}')
    print('\n--- Evaluation on Test Set ---')
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]
    recall = recall_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)
    print(f'Recall: {recall:.4f}')
    print(f'Precision: {precision:.4f}')
    print(f'ROC-AUC: {roc_auc:.4f}')
    print(f'Confusion Matrix:\n{cm}')
    joblib.dump(best_model, os.path.join(MODEL_DIR, 'xgboost_tuned.joblib'))
    print('\nTuned XGBoost model saved.')


if __name__ == '__main__':
    import numpy as np
    optimize_xgboost()
