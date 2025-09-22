# src/data_preprocessing.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split

def load_data(path="data/personality_dataset.csv"):
    df = pd.read_csv(path)
    return df

def basic_cleaning(df):
    # پر کردن مقادیر عددی با میانگین
    num_cols = df.select_dtypes(include=['float','int']).columns.tolist()
    for c in num_cols:
        df[c].fillna(df[c].mean(), inplace=True)
    # پر کردن مقادیر دسته‌ای با forward fill
    cat_cols = df.select_dtypes(include=['object','category']).columns.tolist()
    for c in cat_cols:
        df[c].fillna(method='ffill', inplace=True)
    return df

def encode_features(df):
    # مثال: فرض می‌کنیم ستون Personality شامل "Extrovert"/"Introvert"
    if 'Personality' in df.columns:
        le = LabelEncoder()
        df['Personality_num'] = le.fit_transform(df['Personality'])
    # تبدیل Yes/No به 1/0
    for col in ['Stage_fear','Drained_after_socializing']:
        if col in df.columns:
            df[col+'_num'] = df[col].map({'Yes':1,'No':0})
    return df

def normalize_numeric(df, cols=None):
    if cols is None:
        cols = ['Time_spent_Alone','Social_event_attendance','Going_outside',
                'Friends_circle_size','Post_frequency']
    cols = [c for c in cols if c in df.columns]
    scaler = MinMaxScaler()
    if cols:
        df[cols] = scaler.fit_transform(df[cols])
    return df, scaler

def get_features_and_target(df):
    drop_cols = [c for c in df.columns if c.startswith('Personality_') and c!='Personality_num']
    X = df.drop(drop_cols + ['Personality'], axis=1, errors='ignore')
    y = df['Personality_num']
    # drop non-feature columns (keep numeric and encoded)
    X = X.select_dtypes(include=[np.number])
    return X, y

def split_data(X, y, test_size=0.2, val_size=0.1, random_state=42, stratify=True):
    strat = y if stratify else None
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=strat)
    # split temp to val and test equally
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=random_state, stratify=y_temp if stratify else None)
    return X_train, X_val, X_test, y_train, y_val, y_test

# convenience pipeline
def prepare_data(path="data/personality_dataset.csv"):
    df = load_data(path)
    df = basic_cleaning(df)
    df = encode_features(df)
    df, scaler = normalize_numeric(df)
    X, y = get_features_and_target(df)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    return {'df':df, 'X_train':X_train, 'X_val':X_val, 'X_test':X_test, 'y_train':y_train, 'y_val':y_val, 'y_test':y_test, 'scaler':scaler}
