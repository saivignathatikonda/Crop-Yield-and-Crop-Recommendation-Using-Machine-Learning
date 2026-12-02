# ==========================
# IMPORT LIBRARIES
# ==========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

# ==========================
# LOAD DATASET
# ==========================
df = pd.read_csv("Crop_recommendation.csv")

# Encode target labels
le = LabelEncoder()
df['label'] = le.fit_transform(df['label'])

# Features & target
X = df.drop('label', axis=1)
y = df['label']

# Feature scaling
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==========================
# TRAIN MODELS
# ==========================
dt = DecisionTreeClassifier()
rf = RandomForestClassifier()
gb = GradientBoostingClassifier()

dt.fit(X_train, y_train)
rf.fit(X_train, y_train)
gb.fit(X_train, y_train)

# Predictions
y_dt = dt.predict(X_test)
y_rf = rf.predict(X_test)
y_gb = gb.predict(X_test)

# ==========================
# METRICS FUNCTION
# ==========================
def get_metrics(y_true, y_pred):
    return (
        accuracy_score(y_true, y_pred),
        precision_score(y_true, y_pred, average='macro'),
        recall_score(y_true, y_pred, average='macro'),
        f1_score(y_true, y_pred, average='macro')
    )

dt_res = get_metrics(y_test, y_dt)
rf_res = get_metrics(y_test, y_rf)
gb_res = get_metrics(y_test, y_gb)

# ==========================
# RESULTS TABLE
# ==========================
results = pd.DataFrame({
    "Model": ["Decision Tree", "Random Forest", "Gradient Boosting"],
    "Accuracy": [dt_res[0], rf_res[0], gb_res[0]],
    "Precision": [dt_res[1], rf_res[1], gb_res[1]],
    "Recall": [dt_res[2], rf_res[2], gb_res[2]],
    "F1 Score": [dt_res[3], rf_res[3], gb_res[3]]
})

print("\n===== MODEL COMPARISON =====")
print(results)

# ==========================
# BAR GRAPH
# ==========================
results.set_index("Model")[["Precision","Recall","F1 Score"]].plot(kind="bar")
plt.title("Precision, Recall, F1 Score Comparison")
plt.xticks(rotation=0)
plt.show()

# ==========================
# CONFUSION MATRICES
# ==========================
models = {
    "Decision Tree": y_dt,
    "Random Forest": y_rf,
    "Gradient Boosting": y_gb
}

for name, pred in models.items():
    cm = confusion_matrix(y_test, pred)

    plt.figure()
    plt.imshow(cm)
    plt.title(f"Confusion Matrix - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha='center', va='center')

    plt.show()