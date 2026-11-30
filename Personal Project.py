# -*- coding: utf-8 -*-
"""
Created on Mon Apr 27 18:59:36 2026

@author: Gordon
"""

import numpy as np  
import pandas as pd  
import matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression
import requests

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

from sklearn.preprocessing import StandardScaler

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

# Reading in the data. IT IS ; delim not , wtf

data0 = pd.read_csv("all_months_clean.csv", sep=";")

data0 = data0.rename(columns={
    "order_id": "order_id",
    "total_qty": "total_quantity",
    "total_weight_gr": "total_weight_g",
    "total_returned_qty": "returned_quantity",
    "Total Diskon": "total_discount",
    "product_categories": "product_categories",
    "num_product_categories": "num_categories",
    "Status Pesanan": "order_status",
    "Alasan Pembatalan": "cancellation_reason",
    "Opsi Pengiriman": "shipping_option",
    "Metode Pembayaran": "payment_method",
    "Kota/Kabupaten": "city_regency",
    "Provinsi": "province",
    "Ongkos Kirim Dibayar oleh Pembeli": "shipping_paid_by_buyer",
    "Estimasi Potongan Biaya Pengiriman": "shipping_discount_estimate",
    "Total Pembayaran": "total_payment",
    "Perkiraan Ongkos Kirim": "estimated_shipping_cost",
    "Waktu Pesanan Dibuat": "order_created_time"
})

data0 = data0.drop(columns=["source_file"])

data0["is_cancelled"] = (data0["order_status"] == "Batal").astype(int)

def classify_reason(text):
    if pd.isna(text):
        return "NA"
    
    text = text.lower()
    
    if "ubah pesanan" in text:
        return "Order changed"
    elif "tidak jadi beli" in text:
        return "Changed mind"
    elif "penjual" in text:
        return "Seller cancelled"
    elif "stok" in text:
        return "Out of stock"
    else:
        return "Other"

data0["cancellation_reason_en"] = data0["cancellation_reason"].apply(classify_reason)

data0.groupby("province")["is_cancelled"].mean()

data0 = data0.dropna(subset=['order_created_time'])

#-----------------------------------------------------------------------#
#
# Let's get started
#
#-----------------------------------------------------------------------#

# Making the profit estimate
data0["profit_proxy"] = (
    data0["total_payment"] - data0["estimated_shipping_cost"]
)
# Pull out date and time details
data0["order_created_time"] = pd.to_datetime(data0["order_created_time"])
data0["order_hour"] = data0["order_created_time"].dt.hour
data0["order_dayofweek"] = data0["order_created_time"].dt.dayofweek

data0["is_weekend"] = data0["order_dayofweek"].isin([5,6]).astype(int)
data0["value_per_item"] = data0["total_payment"] / (data0["total_quantity"] + 1)

data0["shipping_ratio"] = data0["estimated_shipping_cost"] / (data0["total_payment"] + 1)

data0["discount_ratio"] = data0["total_discount"] / (data0["total_payment"] + 1)

data0["late_night_order"] = ((data0["order_hour"] >= 22) | (data0["order_hour"] <= 5)).astype(int)

# Phase One
features = ["province", "city_regency", "payment_method", "shipping_option", "order_hour", "is_weekend",
            "total_quantity", "total_weight_g", "total_discount", "value_per_item", "shipping_ratio",
            "discount_ratio","late_night_order"]
target = "is_cancelled"

def group_rare(series, min_count=20):
    counts = series.value_counts()
    return series.apply(lambda x: x if counts[x] >= min_count else "Other")

data0["payment_method"] = group_rare(data0["payment_method"], min_count=20)
data0["shipping_option"] = group_rare(data0["shipping_option"], min_count=20)
data0["city_regency"] = group_rare(data0["city_regency"], min_count=20)

X = data0[features]
y = data0[target]
y_profit = data0["profit_proxy"]

cat_cols = ["province", "city_regency", "payment_method", "shipping_option"]
num_cols = ["order_hour", "is_weekend"]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ("num", "passthrough", num_cols)
])

pipeline_log = Pipeline([
    ("prep", preprocessor),
    ("model", LogisticRegression(max_iter=1000, class_weight="balanced"))
])

X_train, X_test, y_train, y_test, y_profit_train, y_profit_test = train_test_split(
    X, y, y_profit, test_size=0.2, random_state=77
)

pipeline_log.fit(X_train, y_train)

#------------------------------------------------------------#
#
# Profit model
#
#------------------------------------------------------------#

target_profit = "profit_proxy"

pipeline_lin = Pipeline([
    ("prep", preprocessor),
    ("model", LinearRegression())
])

pipeline_lin.fit(X_train, y_profit_train)

from sklearn.metrics import accuracy_score, classification_report

y_pred = pipeline_log.predict(X_test)
print(classification_report(y_test, y_pred))

#------------------------------------------------------------#
#
# Round 2
#
#------------------------------------------------------------#

pipeline_rf = Pipeline([
    ("prep", preprocessor),
    ("model", RandomForestClassifier(n_estimators=100))
])

pipeline_rf.fit(X_train, y_train)

pipeline_xgb = Pipeline([
    ("prep", preprocessor),
    ("model", XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        eval_metric="logloss"
    ))
])

pipeline_xgb.fit(X_train, y_train)
y_prob = pipeline_xgb.predict_proba(X_test)[:, 1]

models = {
    "Logistic Regression": pipeline_log,
    "Random Forest": pipeline_rf,
    "XGBoost": pipeline_xgb
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"\n{name}")
    print(classification_report(y_test, y_pred))

y_prob = pipeline_xgb.predict_proba(X_test)[:,1]
y_pred = (y_prob > 0.3).astype(int)
y_pred_custom = (y_prob > 0.3).astype(int)

print("=== Logistic Regression (threshold=0.3) ===")
print(classification_report(y_test, y_pred_custom))

print("ROC-AUC:", roc_auc_score(y_test, y_prob))

#------------------------------------------------------------#
#
# Round 3
#
#------------------------------------------------------------#

import shap
# ---------------------------------------
# SAFE FEATURE NAME HANDLING (NO CRASH)
# ---------------------------------------

# Get feature names from pipeline
feature_names = pipeline_log.named_steps["prep"].get_feature_names_out()

# Always check size first
print("Number of features:", len(feature_names))

# Inspect safely (no hard-coded index)
print("\nFirst 20 features:")
print(feature_names[:20])

print("\nLast 20 features:")
print(feature_names[-20:])


# ---------------------------------------
# FIND SPECIFIC FEATURES (SAFE DEBUGGING)
# ---------------------------------------

# Example: find all province-related features
province_features = [
    (i, name) for i, name in enumerate(feature_names)
    if "province" in name.lower()
]

print("\nProvince-related features:")
for idx, name in province_features:
    print(idx, name)


# ---------------------------------------
# SAFE SHAP SETUP (NO INDEXING ERRORS)
# ---------------------------------------


rf_model = pipeline_xgb.named_steps["model"]
preprocessor = pipeline_xgb.named_steps["prep"]

# Transform test data
X_test_transformed = preprocessor.transform(X_test)

# Convert sparse → dense if needed (prevents SHAP crashes)
X_test_transformed = np.array(X_test_transformed)

# Build explainer
explainer = shap.TreeExplainer(rf_model)

# Compute SHAP values
shap_values = explainer.shap_values(X_test_transformed)

# Final plot (binary classification → class 1)
shap.summary_plot(
    shap_values,
    X_test_transformed,
    feature_names=feature_names
)
#------------------------------------------------------------#
#
# Round 4
#
#------------------------------------------------------------#

province_risk = data0.groupby("province")["is_cancelled"].mean()
province_profit = data0.groupby("province")["profit_proxy"].mean()

final_table = pd.concat([province_risk, province_profit], axis=1)
final_table.columns = ["cancellation_rate", "avg_profit"]

# Get feature names (safe)
feature_names = pipeline_log.named_steps["prep"].get_feature_names_out()

# OPTIONAL: inspect safely
print(len(feature_names))
print(feature_names[:10])   # preview instead of indexing blindly

final_table = final_table.sort_values("cancellation_rate", ascending=False)

print(final_table.head(10))

final_table["risk_flag"] = (
    (final_table["cancellation_rate"] > final_table["cancellation_rate"].mean()) &
    (final_table["avg_profit"] < final_table["avg_profit"].mean())
)

final_table

#--------------------------------------------------------------#
#
# Time for a province Risk Score card
#
#--------------------------------------------------------------#

province_volume = data0.groupby("province")["order_id"].count()

province_table = pd.concat([
    province_risk,
    province_profit,
    province_volume
], axis=1)

province_table.columns = ["cancellation_rate", "avg_profit", "order_volume"]

province_table["risk_score"] = (
    province_table["cancellation_rate"] * 0.6 +
    (1 - province_table["avg_profit"] / province_table["avg_profit"].max()) * 0.4
)

province_table.sort_values("risk_score", ascending=False).head(10)

plt.scatter(
    province_table["avg_profit"],
    province_table["cancellation_rate"],
    s=province_table["order_volume"]/10,
    alpha=0.6
)

plt.xlabel("Average Profit")
plt.ylabel("Cancellation Rate")
plt.title("Province Risk vs Profitability")
plt.show()

from sklearn.cluster import KMeans

features = province_table[["cancellation_rate", "avg_profit"]]

kmeans = KMeans(n_clusters=3, random_state=0).fit(features)
province_table["cluster"] = kmeans.labels_

#--------------------------------------------------------------#
#
# Sanity Checks
#
#--------------------------------------------------------------#

from sklearn.model_selection import cross_val_score

scores = cross_val_score(pipeline_log, X, y, cv=5, scoring="f1")
print(scores.mean(), scores.std())

def label(row):
    if row["cancellation_rate"] > province_table["cancellation_rate"].mean() and row["avg_profit"] < province_table["avg_profit"].mean():
        return "High risk / Low profit"
    elif row["avg_profit"] > province_table["avg_profit"].mean():
        return "High value"
    else:
        return "Neutral"

province_table["segment"] = province_table.apply(label, axis=1)

province_table

with pd.ExcelWriter("analysis_output.xlsx") as writer:
    province_table.to_excel(writer, sheet_name="Province Table")
    final_table.to_excel(writer, sheet_name="Final Table")
#--------------------------------------------------------------#
#
# Prediction TIME!!!
#
#--------------------------------------------------------------#

# data0['order_hour'] = pd.to_datetime(data0['order_hour'])
data0 = data0.sort_values("order_created_time")

# Splitting the 6 months off
cutoff_date = data0["order_created_time"].max() - pd.DateOffset(months=6)

train = data0[data0["order_created_time"] < cutoff_date]
test = data0[data0["order_created_time"] >= cutoff_date]

# Selecting X and Y
features = [
    "province",
    "city_regency",
    "payment_method",
    "shipping_option",
    "order_hour",
    "is_weekend"
]

X_train = train[features]
y_train = train["is_cancelled"]

X_test = test[features]
y_test = test["is_cancelled"]

# Train it
pipeline_log.fit(X_train, y_train)

# and compare
y_pred = pipeline_log.predict(X_test)

from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))

# The model achieves moderate recall for cancellation events under temporal 
# validation, indicating that while structural and logistical features 
# contribute to prediction, a significant portion of cancellation behavior 
# is driven by unobserved factors.

#--------------------------------------------------------------#
#
# Decision Framework
#
#--------------------------------------------------------------#

def segment(row):
    if row["cancellation_rate"] > province_table["cancellation_rate"].median() and row["avg_profit"] < province_table["avg_profit"].median():
        return "HIGH RISK / LOW PROFIT"
    elif row["avg_profit"] > province_table["avg_profit"].median():
        return "HIGH VALUE"
    else:
        return "MID TIER"

province_table["segment"] = province_table.apply(segment, axis=1)

import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))

plt.scatter(
    province_table["avg_profit"],
    province_table["cancellation_rate"],
    s=province_table["order_volume"]/10,
    alpha=0.6
)

plt.xlabel("Average Profit")
plt.ylabel("Cancellation Rate")
plt.title("Province Risk-Reward Map")
plt.show()

data0["risk_flag"] = pipeline_log.predict_proba(X)[:,1] > 0.6

# 1. Introduction
# problem: cancellations + profitability in Indonesian shipping
# 2. Data & preprocessing
# cleaning
# feature engineering (time, region, payment)
# 3. Models
# logistic regression
# (optional XGBoost mention)
# 4. Evaluation
# time-based split
# F1, recall, limitations
# 5. Explainability (SHAP)
# top drivers of cancellations
# 6. Regional analysis
# province risk-profit segmentation
# 7. Business insights
# actionable recommendations

#----------------------------------------------------------------------#
#
# Risk Table
#
#----------------------------------------------------------------------#

risk_reward = province_table.copy()

risk_reward["risk"] = risk_reward["cancellation_rate"]
risk_reward["reward"] = risk_reward["avg_profit"]

from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()

risk_reward[["risk_norm", "reward_norm"]] = scaler.fit_transform(
    risk_reward[["risk", "reward"]]
)

risk_reward["score"] = risk_reward["reward_norm"] - risk_reward["risk_norm"]

risk_reward.sort_values("score", ascending=False).head(10)

import matplotlib.pyplot as plt

plt.figure(figsize=(8,6))

plt.scatter(
    risk_reward["reward"],
    risk_reward["risk"],
    s=100,
    alpha=0.6
)

plt.xlabel("Average Profit (Reward)")
plt.ylabel("Cancellation Rate (Risk)")
plt.title("Risk vs Reward Map (Provinces)")

# Optional: label points
for i, row in risk_reward.iterrows():
    plt.text(row["reward"], row["risk"], i, fontsize=8)

plt.show()

#================================#
#
# Making a map heat map
#
#================================#
import geopandas as gpd

# Load map
gdf = gpd.read_file("gadm41_IDN_1.json")

print(gdf.columns)  # check province name column

gdf["NAME_1_clean"] = (
    gdf["NAME_1"]
    .str.replace(r"([a-z])([A-Z])", r"\1 \2", regex=True)  # JawaBarat → Jawa Barat
    .str.upper()
)

province_table = province_table.copy()
province_table.index = province_table.index.str.upper()
fix_map = {
    "JAKARTA RAYA": "DKI JAKARTA",
    "BANGKA BELITUNG": "BANGKA BELITUNG",
}

gdf["NAME_1_clean"] = gdf["NAME_1_clean"].replace(fix_map)

merged = gdf.merge(
    province_table,
    left_on="NAME_1_clean",
    right_index=True,
    how="left"
)

import matplotlib.pyplot as plt

merged.plot(
    column="risk_score",
    cmap="Reds",
    legend=True,
    figsize=(10, 8),
    missing_kwds={"color": "lightgrey"}
)

# merged[["NAME_1", "risk_score"]].head(10)
# print(gdf["NAME_1"].unique()[:20])
# print(province_table.index.unique()[:20])



plt.title("Indonesia Province Risk Heatmap")
plt.axis("off")
plt.show()

#===============================================#
# Interactive Heat Map ()
#==============================================#

import folium

m = folium.Map(location=[-2.5, 118], zoom_start=5)

folium.Choropleth(
    geo_data=gdf,
    data=province_table,
    columns=[province_table.index, "risk_score"],
    key_on="feature.properties.province",
    fill_color="Reds",
    legend_name="Risk Score"
).add_to(m)

m.save("indonesia_heatmap.html")


