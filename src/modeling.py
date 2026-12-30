import os
import joblib
import pandas as pd
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, precision_score, roc_auc_score, confusion_matrix, accuracy_score
DATA_DIR = 'processed_data'
MODEL_DIR = 'models'


def load_data():
    X_train = joblib.load(os.path.join(DATA_DIR, 'X_train.joblib'))
    X_test = joblib.load(os.path.join(DATA_DIR, 'X_test.joblib'))
    y_train = joblib.load(os.path.join(DATA_DIR, 'y_train.joblib'))
    y_test = joblib.load(os.path.join(DATA_DIR, 'y_test.joblib'))
    return X_train, X_test, y_train, y_test


def train_and_eval():
    if not os.path.exists(DATA_DIR):
        print(f'Error: {DATA_DIR} not found. Run preprocessing first.')
        return
    print('--- Loading Data ---')
    X_train, X_test, y_train, y_test = load_data()
    print(f'Train Shape: {X_train.shape}, Test Shape: {X_test.shape}')
    models = {'Logistic Regression': LogisticRegression(class_weight=
        'balanced', random_state=42, max_iter=1000), 'Random Forest':
        RandomForestClassifier(random_state=42), 'XGBoost': XGBClassifier(
        use_label_encoder=False, eval_metric='logloss', random_state=42)}
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
    results = []
    print('\n--- Training & Evaluation ---')
    for name, model in models.items():
        print(f'\nTraining {name}...')
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        recall = recall_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)
        conf_mat = confusion_matrix(y_test, y_pred)
        print(f'Recall: {recall:.4f}')
        print(f'Precision: {precision:.4f}')
        print(f'ROC-AUC: {roc_auc:.4f}')
        print(f'Confusion Matrix:\n{conf_mat}')
        results.append({'Model': name, 'Recall': recall, 'Precision':
            precision, 'ROC-AUC': roc_auc})
        safe_name = name.replace(' ', '_').lower()
        joblib.dump(model, os.path.join(MODEL_DIR, f'{safe_name}.joblib'))
    print('\n--- Model Comparison ---')
    df_results = pd.DataFrame(results)
    print(df_results.to_markdown(index=False))


if __name__ == '__main__':
    train_and_eval()
