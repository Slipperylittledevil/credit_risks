# ===== [IMPORTS] =====
import os

from sklearn.datasets import fetch_openml
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ===== [STEP 1 & 2] Load the German Credit dataset, drop missing values =====
# OpenML certificate validation can fail on some macOS setups, so disable
# HTTPS certificate verification for this one dataset download.
os.environ['PYTHONHTTPSVERIFY'] = '0'
X, y = fetch_openml('credit-g', version=1, as_frame=True, return_X_y=True)
df = X.copy()
df['class'] = y
df = df.dropna()                       # one-line NaN removal (Step 2)

# ===== [STEP 3] Feature Selection: >=4 numeric, >=3 nominal =====
numeric_features = ['duration', 'credit_amount', 'age', 'installment_commitment']
nominal_features = ['checking_status', 'credit_history', 'purpose', 'housing']
target = 'class'                        # good / bad credit risk

X = df[numeric_features + nominal_features]
y = df[target]

# ===== [STEP 4] Preprocessing: scale numerics, one-hot encode nominals =====
preprocessor = ColumnTransformer(transformers=[
    ('num', StandardScaler(), numeric_features),
    ('cat', OneHotEncoder(handle_unknown='ignore'), nominal_features)
])
X_processed = preprocessor.fit_transform(X)

# Encode the target to 0/1
y_encoded = (y == 'good').astype(int)

# ===== [STEP 5] Split: 80% train, 10% validation, 10% test =====
# First split off 80% train, 20% temp; then halve temp into val + test.
X_train, X_temp, y_train, y_temp = train_test_split(
    X_processed, y_encoded, test_size=0.20, random_state=0)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=0)

# ===== [STEP 6] Train KNN, tune k on the validation set =====
k_values = [1, 3, 5, 7, 9, 11, 15, 21]
best_k = None
best_val_acc = 0.0

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    val_acc = knn.score(X_val, y_val)
    print(f"k={k:2d}  ->  validation accuracy = {val_acc:.4f}")
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        best_k = k

print(f"\nBest k = {best_k} (validation accuracy = {best_val_acc:.4f})")

# ===== Evaluate the BEST model on the held-out test set =====
best_model = KNeighborsClassifier(n_neighbors=best_k)
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

test_acc = accuracy_score(y_test, y_pred)
print(f"\nFinal test accuracy (k={best_k}): {test_acc:.4f}")
print("\nConfusion matrix (rows = actual, cols = predicted):")
print(confusion_matrix(y_test, y_pred))