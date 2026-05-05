# ================================
# IMPORTS
# ================================
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


# ================================
# LOAD DATA
# ================================
def load_data(path):
    df = pd.read_csv(path)
    return df


# ================================
# PREPROCESS DATA
# ================================
def preprocess_data(df):
    # Separate features and target
    X = df.drop('Class', axis=1)
    y = df['Class']

    # Scale 'Amount'
    scaler = StandardScaler()
    X['Amount'] = scaler.fit_transform(X[['Amount']])

    return X, y


# ================================
# TRAIN TEST SPLIT
# ================================
def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=42)


# ================================
# HANDLE IMBALANCE USING SMOTE
# ================================
def apply_smote(X_train, y_train):
    smote = SMOTE(random_state=42)
    X_res, y_res = smote.fit_resample(X_train, y_train)

    return X_res, y_res