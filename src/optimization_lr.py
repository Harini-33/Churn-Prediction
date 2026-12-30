import os
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import recall_score, precision_score, confusion_matrix, accuracy_score
DATA_DIR = 'processed_data'
MODEL_DIR = 'models'
MODEL_PATH = os.path.join(MODEL_DIR, 'logistic_regression.joblib')


def analyze_thresholds():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(DATA_DIR):
        print('Error: Model or Data not found.')
        return
    print('--- Loading Model & Test Data ---')
    model = joblib.load(MODEL_PATH)
    X_test = joblib.load(os.path.join(DATA_DIR, 'X_test.joblib'))
    y_test = joblib.load(os.path.join(DATA_DIR, 'y_test.joblib'))
    print('Generating Probabilities...')
    y_prob = model.predict_proba(X_test)[:, 1]
    thresholds = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7]
    results = []
    print('\n--- Threshold Analysis (Logistic Regression) ---')
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        recall = recall_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()
        results.append({'Threshold': t, 'Recall': recall, 'Precision':
            precision, 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp})
    df_res = pd.DataFrame(results)
    print(df_res.to_markdown(index=False, floatfmt='.4f'))
    print('\n--- Interpretation Guide ---')
    print(
        'Lower Threshold -> Higher Recall (Catch more churners), Lower Precision (More false alarms)'
        )
    print(
        'Higher Threshold -> Lower Recall (Miss churners), Higher Precision (Certainty)'
        )


if __name__ == '__main__':
    analyze_thresholds()
