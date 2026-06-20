import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# =====================================
# CREATE FOLDERS
# =====================================

os.makedirs("reports", exist_ok=True)
os.makedirs("visualizations", exist_ok=True)

# =====================================
# LOAD DATASET
# =====================================

df = pd.read_csv("D:\Arena\Week 11\Customer_Segmentation\customer_churn.csv")

print("\nDataset Loaded Successfully")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

# =====================================
# HANDLE MISSING VALUES
# =====================================

df.dropna(inplace=True)

# =====================================
# ENCODE CATEGORICAL COLUMNS
# =====================================

label_encoders = {}
from sklearn.preprocessing import LabelEncoder

categorical_cols = [
    "Contract",
    "PaymentMethod",
    "PaperlessBilling"
]

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))

    label_encoders[col] = le

print("\nEncoded Dataset")
print(df.head())

# =====================================
# REMOVE CUSTOMERID FOR ML
# =====================================
print(df.dtypes)
df_ml = df.drop(
    ["CustomerID", "Churn"],
    axis=1
)

# =====================================
# FEATURE SCALING
# =====================================

scaler = StandardScaler()

scaled_data = scaler.fit_transform(df_ml)

print("\nScaling Completed")

# =====================================
# ELBOW METHOD
# =====================================

wcss = []

for i in range(1, 11):

    model = KMeans(
        n_clusters=i,
        random_state=42,
        n_init=10
    )

    model.fit(scaled_data)

    wcss.append(model.inertia_)

plt.figure(figsize=(8,5))

plt.plot(range(1,11), wcss, marker='o')

plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")

plt.savefig("visualizations/elbow_method.png")

plt.close()

print("Elbow Method Saved")

# =====================================
# KMEANS CLUSTERING
# =====================================

kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(
    scaled_data
)

print("\nKMeans Clustering Completed")

print(df["Cluster"].value_counts())

print("\nChurn Distribution")
print(df["Churn"].value_counts())

print("\nCluster vs Churn")
print(pd.crosstab(df["Cluster"], df["Churn"]))

# =====================================
# HIERARCHICAL CLUSTERING
# =====================================

hc = AgglomerativeClustering(
    n_clusters=3
)

df["HC_Cluster"] = hc.fit_predict(
    scaled_data
)

print("Hierarchical Clustering Completed")

# =====================================
# SEGMENT ANALYSIS
# =====================================

segment_profile = df.groupby(
    "Cluster"
).mean(numeric_only=True)

print("\nSegment Profiles")

print(segment_profile)

segment_profile.to_csv(
    "reports/segment_profiles.csv"
)

# =====================================
# SEGMENT PROFILE MARKDOWN
# =====================================

with open(
    "reports/segment_profiles.md",
    "w",
    encoding="utf-8"
) as f:

    f.write("# Customer Segment Profiles\n\n")

    for seg in sorted(df["Cluster"].unique()):

        count = len(df[df["Cluster"] == seg])

        percent = round(
            (count / len(df)) * 100,
            2
        )

        f.write(
            f"## Segment {seg}\n"
        )

        f.write(
            f"- Customers: {count}\n"
        )

        f.write(
            f"- Percentage: {percent}%\n\n"
        )

print("segment_profiles.md Saved")

# =====================================
# TARGET COLUMN
# =====================================

TARGET = "Churn"

results = []

# =====================================
# MODEL FOR EACH SEGMENT
# =====================================

for seg in sorted(df["Cluster"].unique()):

    print(
        f"\n======================"
    )

    print(
        f"SEGMENT {seg}"
    )

    print(
        f"======================"
    )

    segment_data = df[
        df["Cluster"] == seg
    ]

    if len(segment_data) < 20:

        print(
            "Not enough records."
        )

        continue

    X = segment_data.drop(
        [
            "CustomerID",
            "Cluster",
            "HC_Cluster",
            TARGET
        ],
        axis=1
    )

    y = segment_data[TARGET]

    if len(y.unique()) < 2:

        print(
            "Only one class present."
        )

        continue

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # =================================
    # HYPERPARAMETER TUNING
    # =================================

    params = {

        "n_estimators": [100, 200],

        "max_depth": [5, 10, None],

        "min_samples_split": [2, 5]
    }

    grid = GridSearchCV(

        RandomForestClassifier(
            random_state=42
        ),

        params,

        cv=3,

        scoring="accuracy"
    )

    grid.fit(
        X_train,
        y_train
    )

    model = grid.best_estimator_

    print(
        "Best Parameters:"
    )

    print(
        grid.best_params_
    )

    # =================================
    # PREDICTIONS
    # =================================

    pred = model.predict(
        X_test
    )

    acc = accuracy_score(
        y_test,
        pred
    )

    prec = precision_score(
        y_test,
        pred,
        zero_division=0
    )

    rec = recall_score(
        y_test,
        pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        pred,
        zero_division=0
    )

    try:

        probs = model.predict_proba(
            X_test
        )[:,1]

        roc = roc_auc_score(
            y_test,
            probs
        )

    except:

        roc = 0

    print(
        f"Accuracy : {acc:.4f}"
    )

    print(
        f"Precision: {prec:.4f}"
    )

    print(
        f"Recall   : {rec:.4f}"
    )

    print(
        f"F1 Score : {f1:.4f}"
    )

    print(
        f"ROC AUC  : {roc:.4f}"
    )

    results.append([

        seg,

        acc,

        prec,

        rec,

        f1,

        roc,

        str(grid.best_params_)
    ])

    # =================================
    # FEATURE IMPORTANCE
    # =================================

    importance = model.feature_importances_

    plt.figure(figsize=(8,5))

    plt.barh(
        X.columns,
        importance
    )

    plt.title(
        f"Feature Importance Segment {seg}"
    )

    plt.tight_layout()

    plt.savefig(
        f"visualizations/feature_importance_segment_{seg}.png"
    )

    plt.close()

# =====================================
# SAVE RESULTS
# =====================================

results_df = pd.DataFrame(

    results,

    columns=[

        "Segment",

        "Accuracy",

        "Precision",

        "Recall",

        "F1 Score",

        "ROC AUC",

        "Best Parameters"
    ]
)

results_df.to_csv(

    "reports/model_evaluation_results.csv",

    index=False
)

print(
    "\nEvaluation Results Saved"
)

# =====================================
# BUSINESS RECOMMENDATIONS
# =====================================

with open(
    "reports/business_recommendations.txt",
    "w",
    encoding="utf-8"
) as f:

    f.write(
        "CUSTOMER SEGMENT RECOMMENDATIONS\n\n"
    )

    f.write(
        "Segment 0 - Premium Customers\n"
        "Offer VIP rewards and loyalty programs.\n\n"
    )

    f.write(
        "Segment 1 - Budget Customers\n"
        "Provide discounts and promotional offers.\n\n"
    )

    f.write(
        "Segment 2 - Loyal Customers\n"
        "Create referral and membership programs.\n"
    )

print(
    "Business Recommendations Saved"
)

print(
    "\nPROJECT COMPLETED SUCCESSFULLY"
)