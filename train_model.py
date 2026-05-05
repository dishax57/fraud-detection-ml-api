# ================================
# IMPORTS
# ================================
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import xgboost as xgb
import joblib

from preprocessing import load_data, preprocess_data, split_data, apply_smote


# ================================
# LOAD + PREPROCESS
# ================================
df = load_data('data/raw/creditcard.csv')
X, y = preprocess_data(df)

X_train, X_test, y_train, y_test = split_data(X, y)

# Apply SMOTE
X_train, y_train = apply_smote(X_train, y_train)


# ================================
# MODELS
# ================================
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(),
    "XGBoost": xgb.XGBClassifier(eval_metric='logloss')
}


# ================================
# TRAIN + EVALUATE
# ================================
best_model = None
best_score = 0

for name, model in models.items():
    print(f"\n🔹 Training {name}...")

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print(f"\n{name} Results:")
    print(classification_report(y_test, y_pred))

    # Use F1-score for fraud class (1)
    score = classification_report(y_test, y_pred, output_dict=True)['1']['f1-score']

    if score > best_score:
        best_score = score
        best_model = model


# ================================
# SAVE BEST MODEL
# ================================
joblib.dump(best_model, 'models/best_model.pkl')

print("\n✅ Best model saved!")