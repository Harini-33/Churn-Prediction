import pandas as pd
import numpy as np
import os
FILE_PATH = 'Telco_customer_churn.xlsx'
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)


def analyze():
    if not os.path.exists(FILE_PATH):
        print(f'Error: {FILE_PATH} not found.')
        return
    print('--- Loading Dataset ---')
    try:
        df = pd.read_excel(FILE_PATH)
    except Exception as e:
        print(f'Error reading file: {e}')
        try:
            df = pd.read_excel(FILE_PATH, engine='openpyxl')
        except Exception as e2:
            print(f'Error reading file with openpyxl: {e2}')
            return
    print(f'Shape: {df.shape}')
    print(f'Columns: {df.columns.tolist()}')
    print('\n--- Data Types ---')
    print(df.dtypes)
    print('\n--- Total Charges Analysis ---')
    if 'Total Charges' in df.columns:
        if pd.api.types.is_numeric_dtype(df['Total Charges']):
            print('Total Charges is already numeric.')
        else:
            print(
                'Total Charges is NOT numeric (Object type). Checking for non-numeric values...'
                )
            non_numeric = df[pd.to_numeric(df['Total Charges'], errors=
                'coerce').isna()]
            print(
                f'Count of non-numeric entries in Total Charges: {len(non_numeric)}'
                )
            if len(non_numeric) > 0:
                print('Sample non-numeric values:')
                print(non_numeric['Total Charges'].unique())
    else:
        print('Total Charges column not found.')
    print('\n--- Missing / Blank Value Analysis ---')
    nulls = df.isnull().sum()
    print('Null values per column:')
    print(nulls[nulls > 0])
    print("Blank strings (' ') counts in object columns:")
    for col in df.select_dtypes(include=['object']).columns:
        empty_count = (df[col] == ' ').sum()
        if empty_count > 0:
            print(f'{col}: {empty_count}')
    print('\n--- Churn Class Distribution ---')
    target_col = 'Churn Label' if 'Churn Label' in df.columns else 'Churn'
    if target_col in df.columns:
        counts = df[target_col].value_counts()
        percent = df[target_col].value_counts(normalize=True) * 100
        dist = pd.DataFrame({'Count': counts, 'Percentage': percent})
        print(dist)
    else:
        print('Churn Label column not found.')
    print('\n--- Summary Statistics (Numerical) ---')
    print(df.describe())
    print('\n--- Churn vs Key Features ---')
    if target_col in df.columns:
        tenure_col = ('Tenure Months' if 'Tenure Months' in df.columns else
            'tenure')
        if tenure_col in df.columns:
            print(f'\nChurn vs {tenure_col} (Mean):')
            print(df.groupby(target_col)[tenure_col].describe()[['count',
                'mean', 'std', 'min', 'max']])
        monthly_col = ('Monthly Charges' if 'Monthly Charges' in df.columns
             else 'MonthlyCharges')
        if monthly_col in df.columns:
            print(f'\nChurn vs {monthly_col} (Mean):')
            print(df.groupby(target_col)[monthly_col].describe()[['count',
                'mean', 'std', 'min', 'max']])
        if 'Contract' in df.columns:
            print('\nChurn vs Contract (Counts):')
            ct = pd.crosstab(df['Contract'], df[target_col], normalize='index'
                ) * 100
            print(ct)


if __name__ == '__main__':
    analyze()
