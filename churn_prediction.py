# ==========================
# Telco Churn Logistic Regression
# ==========================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, log_loss
import shap

# --------------------------
# 1. Load & Clean Data
# --------------------------
data = pd.read_csv('/Users/macair45/Downloads/WA_Fn-UseC_-Telco-Customer-Churn.csv')
df = pd.DataFrame(data)

# lowercase column names & remove leading/trailing spaces
df.columns = df.columns.str.lower().str.strip()

# Drop customerID (not a feature)
df = df.drop(columns=['customerid'])

# Convert target to binary
df['churn_val'] = np.where(df['churn'] == 'Yes', 1, 0)

# --------------------------
# 2. Feature Selection
# --------------------------
num_cols = df.select_dtypes(include=['float64', 'int64']).columns.to_list()
# remove target from numeric if present
num_cols = [col for col in num_cols if col != 'churn_val']

cat_cols = df.select_dtypes(exclude=['float64', 'int64']).columns.to_list()
# remove target from categorical if present
cat_cols = [col for col in cat_cols if col != 'churn']

X = df.drop(columns=['churn_val', 'churn'])  # drop both target columns
y = df['churn_val']

# --------------------------
# 3. Train/Test Split
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, stratify=y, random_state=67
)

# --------------------------
# 4. Preprocessing Pipeline
# --------------------------
preprocessor = ColumnTransformer([
    ('numscale', StandardScaler(), num_cols),
    ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore'), cat_cols)
])

pipeline = Pipeline([
    ('preprocess', preprocessor),
    ('model', LogisticRegression(max_iter=1000))
])

# --------------------------
# 5. Train Model
# --------------------------
pipeline.fit(X_train, y_train)

# --------------------------
# 6. Predictions & Metrics
# --------------------------
y_pred = pipeline.predict(X_test)
y_prob = pipeline.predict_proba(X_test)[:,1]

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_prob))


# Get predicted probabilities for the positive class
y_prob = pipeline.predict_proba(X_test)[:,1]

# Compute log loss
loss = log_loss(y_test, y_prob)
print("Log Loss:", loss)

one_score = y_train.mean()
zero_score = 1-one_score
print(one_score,zero_score)
# For every test sample, predict the probability = training set class frequency
y_baseline_prob = np.full(shape=y_test.shape, fill_value=one_score)
from sklearn.metrics import log_loss

baseline_loss = log_loss(y_test, y_baseline_prob)
print("Baseline Log Loss:", baseline_loss)


