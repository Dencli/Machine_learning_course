import pandas as pd
import numpy as np

def preprocess_data(df, loaded_data):
    df = df.copy()
    
    df = df.drop(columns='torque', errors='ignore')
    
    for col in ['mileage', 'engine', 'max_power']:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.to_numeric(df[col].astype('string').str.replace(r'[^\d.]', '', regex=True),errors='coerce')
        
    medians = loaded_data['medians']

    df = df.fillna(medians)

    for col in ['engine', 'seats']:
        df[col] = df[col].astype(int)
        
    categorical_columns = loaded_data['categorical_columns']
    
    df = pd.get_dummies(df,
    columns=categorical_columns,
    drop_first=False)
    
    df = df.reindex(
    columns= loaded_data['columns'],
    fill_value=0)
    return df