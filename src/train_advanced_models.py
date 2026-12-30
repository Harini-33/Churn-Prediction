import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.cluster import KMeans
import xgboost as xgb
import joblib
import os
print('Starting Phase 1: Advanced ML Traning...')
RAW_FILE = 'Telco_customer_churn.xlsx'
DATA_DIR = 'processed_data'
MODEL_DIR = 'models'
df = pd.read_excel(RAW_FILE)
df['Total Charges'] = pd.to_numeric(df['Total Charges'], errors='coerce')
df['Total Charges'].fillna(df['Monthly Charges'], inplace=True)
df['ChurnValue'] = df['Churn Label'].map({'Yes': 1, 'No': 0})
print('Training KMeans Clustering...')
cluster_features = ['Monthly Charges', 'Total Charges', 'Tenure Months']
X_cluster = df[cluster_features].copy()
scaler = MinMaxScaler()
X_cluster_scaled = scaler.fit_transform(X_cluster)
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(X_cluster_scaled)
cluster_map = {(0): 'Standard Tier (Stable)', (1): 'High-Value Loyalists',
    (2): 'New / Low-Value', (3): 'Premium At-Risk'}
df['Persona'] = df['Cluster'].map(cluster_map)
joblib.dump(kmeans, os.path.join(MODEL_DIR, 'kmeans_clustering.joblib'))
joblib.dump(scaler, os.path.join(MODEL_DIR, 'cluster_scaler.joblib'))
print('Training CLTV Regressor...')
df['Calculated_CLTV'] = np.where(df['ChurnValue'] == 1, df['Total Charges'],
    df['Total Charges'] + df['Monthly Charges'] * 24)
cltv_features = ['Gender', 'Senior Citizen', 'Partner', 'Dependents',
    'Internet Service', 'Phone Service', 'Multiple Lines',
    'Online Security', 'Device Protection', 'Tech Support', 'Streaming TV',
    'Streaming Movies', 'Contract', 'Payment Method', 'Monthly Charges']
X_cltv = df[cltv_features]
y_cltv = df['Calculated_CLTV']
numeric_cols = ['Monthly Charges']
categorical_cols = [c for c in cltv_features if c != 'Monthly Charges']
preprocessor_cltv = ColumnTransformer(transformers=[('num', StandardScaler(
    ), numeric_cols), ('cat', OneHotEncoder(handle_unknown='ignore', drop=
    'first'), categorical_cols)])
rf_cltv = Pipeline(steps=[('preprocessor', preprocessor_cltv), ('regressor',
    RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42))])
rf_cltv.fit(X_cltv, y_cltv)
joblib.dump(rf_cltv, os.path.join(MODEL_DIR, 'cltv_regressor.joblib'))
_, X_test_raw, _, _ = train_test_split(df, df['ChurnValue'], test_size=0.2,
    random_state=42, stratify=df['ChurnValue'])
joblib.dump(X_test_raw, os.path.join(DATA_DIR, 'X_test_enriched.joblib'))
print('Phase 1 Complete. Models saved to /models and /processed_data.')
