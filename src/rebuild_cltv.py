"""Rebuild the CLTV pipeline with the installed scikit-learn version."""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = [
    'Gender', 'Senior Citizen', 'Partner', 'Dependents', 'Internet Service',
    'Phone Service', 'Multiple Lines', 'Online Security', 'Device Protection',
    'Tech Support', 'Streaming TV', 'Streaming Movies', 'Contract',
    'Payment Method', 'Monthly Charges',
]


def main():
    df = pd.read_excel('Telco_customer_churn.xlsx')
    total = pd.to_numeric(df['Total Charges'], errors='coerce').fillna(df['Monthly Charges'])
    target = np.where(df['Churn Label'].eq('Yes'), total, total + df['Monthly Charges'] * 24)
    preprocessing = ColumnTransformer([
        ('num', StandardScaler(), ['Monthly Charges']),
        ('cat', OneHotEncoder(handle_unknown='ignore', drop='first'), FEATURES[:-1]),
    ])
    model = Pipeline([
        ('preprocessor', preprocessing),
        ('regressor', RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)),
    ])
    model.fit(df[FEATURES], target)
    joblib.dump(model, 'models/cltv_regressor_local.joblib')
    print('Saved models/cltv_regressor_local.joblib')


if __name__ == '__main__':
    main()
