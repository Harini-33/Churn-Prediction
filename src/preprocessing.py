import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
FILE_PATH = 'Telco_customer_churn.xlsx'
OUTPUT_DIR = 'processed_data'


def preprocessing():
    if not os.path.exists(FILE_PATH):
        print(f'Error: {FILE_PATH} not found.')
        return
    print('--- Loading Dataset ---')
    try:
        df = pd.read_excel(FILE_PATH)
    except Exception as e:
        print(f'Error reading file: {e}')
        return
    drop_cols = ['CustomerID', 'Churn Reason', 'Churn Value', 'Zip Code',
        'Lat Long', 'Count', 'Country', 'State', 'City', 'Latitude',
        'Longitude', 'Churn Score', 'CLTV']
    existing_drops = [c for c in drop_cols if c in df.columns]
    print(f'Dropping columns: {existing_drops}')
    df = df.drop(columns=existing_drops)
    target_col = 'Churn Label'
    if target_col not in df.columns:
        print(f'Target column {target_col} not found!')
        return
    print('Mapping Target (Yes/No -> 1/0)...')
    df[target_col] = df[target_col].map({'Yes': 1, 'No': 0})
    X = df.drop(columns=[target_col])
    y = df[target_col]
    numeric_features = ['Tenure Months', 'Monthly Charges', 'Total Charges']
    categorical_features = [c for c in X.columns if c not in numeric_features]
    print(f'Numerical Features: {numeric_features}')
    print(f'Categorical Features: {categorical_features}')
    X['Total Charges'] = pd.to_numeric(X['Total Charges'], errors='coerce')
    numeric_transformer = Pipeline(steps=[('imputer', SimpleImputer(
        strategy='median')), ('scaler', StandardScaler())])
    categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(
        handle_unknown='ignore', sparse_output=False))])
    preprocessor = ColumnTransformer(transformers=[('num',
        numeric_transformer, numeric_features), ('cat',
        categorical_transformer, categorical_features)])
    pipeline = Pipeline(steps=[('preprocessor', preprocessor)])
    print('Performing 80/20 Stratified Split...')
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
        random_state=42, stratify=y)
    print('Fitting Pipeline...')
    X_train_processed = pipeline.fit_transform(X_train)
    X_test_processed = pipeline.transform(X_test)
    ohe = pipeline.named_steps['preprocessor'].named_transformers_['cat'][
        'onehot']
    cat_feature_names = ohe.get_feature_names_out(categorical_features)
    final_features = numeric_features + list(cat_feature_names)
    print('\n--- Phase 2 Deliverables ---')
    print(f'X_train shape: {X_train_processed.shape}')
    print(f'X_test shape: {X_test_processed.shape}')
    print(f'y_train shape: {y_train.shape}')
    print(f'y_test shape: {y_test.shape}')
    print(f'Final Feature Count: {len(final_features)}')
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    print(f'Saving artifacts to {OUTPUT_DIR}...')
    joblib.dump(pipeline, os.path.join(OUTPUT_DIR,
        'preprocessing_pipeline.joblib'))
    joblib.dump(X_train_processed, os.path.join(OUTPUT_DIR, 'X_train.joblib'))
    joblib.dump(X_test_processed, os.path.join(OUTPUT_DIR, 'X_test.joblib'))
    joblib.dump(y_train, os.path.join(OUTPUT_DIR, 'y_train.joblib'))
    joblib.dump(y_test, os.path.join(OUTPUT_DIR, 'y_test.joblib'))
    joblib.dump(final_features, os.path.join(OUTPUT_DIR,
        'feature_names.joblib'))
    print('Phase 2 Complete.')


if __name__ == '__main__':
    preprocessing()
