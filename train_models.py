# Crop Recommendation: Four Models + RFXG (Simple Version)
# Run this file once before starting the Streamlit app.
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier

# 1. Load data
csv = pd.read_csv('Crop_recommendation.csv')
print('Dataset:', csv.shape, 'Missing values:', csv.isnull().sum().sum())
if csv.isnull().sum().sum() != 0:
    raise ValueError('Please remove missing values before training.')

# 2. Inputs X and output y
columns = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
X = csv[columns]
encoder = LabelEncoder()
y = encoder.fit_transform(csv['label'])

# 3. Training 80%, testing 20%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
print('Train:', len(X_train), 'Test:', len(X_test))

# 4. Four algorithms
models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'Extra Trees': ExtraTreesClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42,
                            eval_metric='mlogloss', n_jobs=2)
}

# 5. Cross-validation, then final training and testing
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = []
for name, model in models.items():
    cv_accuracy = cross_val_score(model, X_train, y_train, cv=cv, scoring='accuracy')
    model.fit(X_train, y_train)
    prediction = model.predict(X_test)
    results.append({
        'Model': name,
        'CV Accuracy': round(cv_accuracy.mean() * 100, 2),
        'Test Accuracy': round(accuracy_score(y_test, prediction) * 100, 2),
        'Precision': round(precision_score(y_test, prediction, average='macro', zero_division=0) * 100, 2),
        'Recall': round(recall_score(y_test, prediction, average='macro', zero_division=0) * 100, 2),
        'F1 Score': round(f1_score(y_test, prediction, average='macro', zero_division=0) * 100, 2)
    })
    print(name, ':', results[-1]['Test Accuracy'], '%')

# 6. RFXG: average RF and XGBoost class probabilities
rf = models['Random Forest'].predict_proba(X_test)
xgb = models['XGBoost'].predict_proba(X_test)
rfxg_prediction = np.argmax((rf + xgb) / 2, axis=1)
results.append({
    'Model': 'RFXG Soft Voting', 'CV Accuracy': np.nan,
    'Test Accuracy': round(accuracy_score(y_test, rfxg_prediction) * 100, 2),
    'Precision': round(precision_score(y_test, rfxg_prediction, average='macro', zero_division=0) * 100, 2),
    'Recall': round(recall_score(y_test, rfxg_prediction, average='macro', zero_division=0) * 100, 2),
    'F1 Score': round(f1_score(y_test, rfxg_prediction, average='macro', zero_division=0) * 100, 2)
})

# 7. Save one results table and one model file
pd.DataFrame(results).to_csv('model_results.csv', index=False)
joblib.dump({'models': models, 'encoder': encoder, 'columns': columns}, 'trained_models.joblib')
print('\n', pd.DataFrame(results).to_string(index=False))
