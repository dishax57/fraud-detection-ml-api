from preprocessing import load_data, preprocess_data, split_data, apply_smote

# Load data
df = load_data('data/raw/creditcard.csv')

# Preprocess
X, y = preprocess_data(df)

# Split
X_train, X_test, y_train, y_test = split_data(X, y)

print("Before SMOTE:", y_train.value_counts())

# Apply SMOTE
X_res, y_res = apply_smote(X_train, y_train)

print("After SMOTE:", y_res.value_counts())