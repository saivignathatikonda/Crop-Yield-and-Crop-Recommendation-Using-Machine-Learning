# ============================================
# IMPORT LIBRARIES
# ============================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.metrics import roc_curve
from sklearn.metrics import auc

import joblib

# ============================================
# LOAD DATASET
# ============================================

df = pd.read_excel("crop_production.csv.xlsx")

print(df.head())
print(df.shape)

# ============================================
# REMOVE DUPLICATES
# ============================================

df.drop_duplicates(inplace=True)

# ============================================
# HANDLE MISSING VALUES
# ============================================

for col in df.columns:

    if df[col].dtype == 'object':
        df[col].fillna(df[col].mode()[0], inplace=True)

    else:
        df[col].fillna(df[col].median(), inplace=True)

print(df.isnull().sum())

# ============================================
# LABEL ENCODING
# ============================================

encoder = LabelEncoder()

for col in df.columns:

    if df[col].dtype == 'object':
        df[col] = encoder.fit_transform(df[col])

# ============================================
# TARGET COLUMN
# ============================================

# Convert Production into Binary Classification

median_value = df["Production"].median()

df["Production"] = np.where(df["Production"] >= median_value, 1, 0)

print(df["Production"].value_counts())

# ============================================
# SPLIT FEATURES AND LABEL
# ============================================

X = df.drop("Production", axis=1)

y = df["Production"]

# ============================================
# TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y

)

print(X_train.shape)
print(X_test.shape)

# ============================================
# FEATURE SCALING
# ============================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)
# ==========================================================
# MACHINE LEARNING MODELS
# ==========================================================

models = {

    "Logistic Regression": LogisticRegression(max_iter=1000),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),

    "KNN": KNeighborsClassifier(
        n_neighbors=5
    ),

    "XGBoost": XGBClassifier(
        random_state=42,
        eval_metric='logloss'
    )

}

accuracy_list = []
precision_list = []
recall_list = []
f1_list = []

predictions = {}

# ==========================================================
# TRAINING
# ==========================================================

for name, model in models.items():

    print("="*60)
    print(name)
    print("="*60)

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    predictions[name] = pred

    acc = accuracy_score(y_test, pred)

    pre = precision_score(y_test, pred)

    rec = recall_score(y_test, pred)

    f1 = f1_score(y_test, pred)

    accuracy_list.append(acc)

    precision_list.append(pre)

    recall_list.append(rec)

    f1_list.append(f1)

    print("Accuracy :", round(acc,4))
    print("Precision:", round(pre,4))
    print("Recall   :", round(rec,4))
    print("F1 Score :", round(f1,4))

    print("\nClassification Report\n")

    print(classification_report(y_test,pred))

# ==========================================================
# RESULTS TABLE
# ==========================================================

results = pd.DataFrame({

    "Model":list(models.keys()),
    "Accuracy":accuracy_list,
    "Precision":precision_list,
    "Recall":recall_list,
    "F1 Score":f1_list

})

print("\n")
print(results)

# ==========================================================
# SAVE BEST MODEL
# ==========================================================

best_model = results.sort_values(
    by="Accuracy",
    ascending=False
).iloc[0]["Model"]

print("\nBest Model :",best_model)

joblib.dump(models[best_model],"best_model.pkl")

joblib.dump(scaler,"scaler.pkl")

print("Model Saved Successfully")
# =====================================================
# CONFUSION MATRIX
# =====================================================

for name in models.keys():

    plt.figure(figsize=(5,4))

    cm = confusion_matrix(y_test, predictions[name])

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues"
    )

    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()


# =====================================================
# ROC CURVE
# =====================================================

plt.figure(figsize=(8,6))

for name, model in models.items():

    if hasattr(model, "predict_proba"):

        probs = model.predict_proba(X_test)[:,1]

        fpr, tpr, threshold = roc_curve(y_test, probs)

        roc_auc = auc(fpr, tpr)

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=name+" AUC="+str(round(roc_auc,3))
        )

plt.plot([0,1],[0,1],'k--')

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()


# =====================================================
# ACCURACY GRAPH
# =====================================================

plt.figure(figsize=(8,5))

plt.bar(results["Model"],results["Accuracy"],color="green")

plt.title("Accuracy Comparison")

plt.ylabel("Accuracy")

plt.xticks(rotation=15)

plt.ylim(0,1)

for i,v in enumerate(results["Accuracy"]):
    plt.text(i,v+0.01,str(round(v,3)),ha='center')

plt.show()


# =====================================================
# PRECISION GRAPH
# =====================================================

plt.figure(figsize=(8,5))

plt.bar(results["Model"],results["Precision"],color="orange")

plt.title("Precision Comparison")

plt.ylabel("Precision")

plt.xticks(rotation=15)

plt.ylim(0,1)

for i,v in enumerate(results["Precision"]):
    plt.text(i,v+0.01,str(round(v,3)),ha='center')

plt.show()


# =====================================================
# RECALL GRAPH
# =====================================================

plt.figure(figsize=(8,5))

plt.bar(results["Model"],results["Recall"],color="red")

plt.title("Recall Comparison")

plt.ylabel("Recall")

plt.xticks(rotation=15)

plt.ylim(0,1)

for i,v in enumerate(results["Recall"]):
    plt.text(i,v+0.01,str(round(v,3)),ha='center')

plt.show()


# =====================================================
# F1 SCORE GRAPH
# =====================================================

plt.figure(figsize=(8,5))

plt.bar(results["Model"],results["F1 Score"],color="purple")

plt.title("F1 Score Comparison")

plt.ylabel("F1 Score")

plt.xticks(rotation=15)

plt.ylim(0,1)

for i,v in enumerate(results["F1 Score"]):
    plt.text(i,v+0.01,str(round(v,3)),ha='center')

plt.show()


# =====================================================
# COMBINED PERFORMANCE GRAPH
# =====================================================

x = np.arange(len(results["Model"]))

width = 0.2

plt.figure(figsize=(12,6))

plt.bar(x-width*1.5,results["Accuracy"],width,label="Accuracy")

plt.bar(x-width/2,results["Precision"],width,label="Precision")

plt.bar(x+width/2,results["Recall"],width,label="Recall")

plt.bar(x+width*1.5,results["F1 Score"],width,label="F1 Score")

plt.xticks(x,results["Model"])

plt.ylabel("Score")

plt.title("Machine Learning Model Performance Comparison")

plt.ylim(0,1)

plt.legend()

plt.grid(axis='y',linestyle='--',alpha=0.4)

plt.show()


# =====================================================
# FINAL RESULTS
# =====================================================

print("\n================ FINAL PERFORMANCE ================\n")

print(results.sort_values(by="Accuracy",ascending=False))

print("\n===================================================\n")