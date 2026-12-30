import os
import joblib
import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
DATA_DIR = 'processed_data'
MODEL_DIR = 'models'
REPORT_DIR = 'reports/figures'


def explain_model():
    if not os.path.exists(MODEL_DIR) or not os.path.exists(DATA_DIR):
        print('Error: Model or Data not found.')
        return
    if not os.path.exists(REPORT_DIR):
        os.makedirs(REPORT_DIR)
    print('--- Loading Data & Model ---')
    X_train = joblib.load(os.path.join(DATA_DIR, 'X_train.joblib'))
    X_test = joblib.load(os.path.join(DATA_DIR, 'X_test.joblib'))
    y_test = joblib.load(os.path.join(DATA_DIR, 'y_test.joblib'))
    model = joblib.load(os.path.join(MODEL_DIR, 'xgboost_tuned.joblib'))
    feature_names = joblib.load(os.path.join(DATA_DIR, 'feature_names.joblib'))
    print(f'Model expects {model.n_features_in_} features.')
    print(f'X_test has {X_test.shape[1]} features.')
    X_test_df = pd.DataFrame(X_test, columns=feature_names)
    X_explain = X_test_df
    print('Initializing SHAP TreeExplainer...')
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_explain)
    print('Generating Global Summary Plot...')
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_explain, show=False)
    plt.title('SHAP Summary Plot (Global Feature Importance)')
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, 'shap_summary.png'))
    plt.close()
    print('Generating Feature Importance Bar Plot...')
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_explain, plot_type='bar', show=False)
    plt.title('Top Feature Importance (Mean |SHAP|)')
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, 'shap_importance.png'))
    plt.close()
    print('Analyzing Individual High-Risk Customer...')
    y_prob = model.predict_proba(X_test)[:, 1]
    high_risk_indices = np.where((y_prob > 0.85) & (y_test == 1))[0]
    if len(high_risk_indices) > 0:
        idx = high_risk_indices[0]
        print(f'Explaining Customer Index: {idx} (Prob: {y_prob[idx]:.4f})')
        plt.figure(figsize=(10, 6))
        try:
            shap.plots._waterfall.waterfall_legacy(explainer.expected_value,
                shap_values[idx], feature_names=feature_names, show=False)
            plt.title(f'Why this Customer Churned? (Prob: {y_prob[idx]:.2f})')
            plt.tight_layout()
            plt.savefig(os.path.join(REPORT_DIR,
                'shap_individual_waterfall.png'))
            plt.close()
        except Exception as e:
            print(f'Could not generate waterfall plot: {e}')
    else:
        print('No high risk customer (>0.85) found?')
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[::-1][:5]
    print('\n--- Top 5 Churn Drivers (Business Interpretation) ---')
    for i in top_indices:
        feat = feature_names[i]
        score = mean_abs_shap[i]
        print(f'Feature: {feat}, Importance: {score:.4f}')
    print(f'\nPlots saved to {REPORT_DIR}')


if __name__ == '__main__':
    explain_model()
