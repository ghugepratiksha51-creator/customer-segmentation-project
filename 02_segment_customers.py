"""
Step 2: Feature engineering (RFM + demographics) and K-Means clustering.
"""
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

pd.set_option("display.width", 120)

df = pd.read_csv("/home/claude/customer_segmentation/transactions.csv", parse_dates=["InvoiceDate"])
df["OrderValue"] = df["Quantity"] * df["UnitPrice"]

snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

# ---- RFM feature engineering ----
rfm = df.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("OrderValue", "sum"),
    AvgOrderValue=("OrderValue", "mean"),
    Age=("Age", "first"),
    Gender=("Gender", "first"),
    Region=("Region", "first"),
    FavoriteCategory=("Category", lambda x: x.mode()[0]),
).reset_index()

rfm.to_csv("/home/claude/customer_segmentation/rfm_features.csv", index=False)

# ---- Prepare feature matrix ----
numeric_features = ["Recency", "Frequency", "Monetary", "AvgOrderValue", "Age"]
X_numeric = rfm[numeric_features].copy()

# log-transform skewed monetary/frequency features (common RFM practice)
for col in ["Frequency", "Monetary", "AvgOrderValue"]:
    X_numeric[col] = np.log1p(X_numeric[col])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_numeric)

# ---- Find optimal k via elbow + silhouette ----
inertias, sil_scores = [], []
k_range = range(2, 9)
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X_scaled)
    inertias.append(km.inertia_)
    sil_scores.append(silhouette_score(X_scaled, labels))

elbow_results = pd.DataFrame({"k": list(k_range), "inertia": inertias, "silhouette": sil_scores})
elbow_results.to_csv("/home/claude/customer_segmentation/elbow_results.csv", index=False)
print(elbow_results)

best_k = elbow_results.loc[elbow_results["silhouette"].idxmax(), "k"]
best_k = int(best_k)
print(f"\nChosen k (best silhouette score) = {best_k}")

# ---- Final clustering ----
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
rfm["Cluster"] = kmeans.fit_predict(X_scaled)

# PCA for 2D visualization
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(X_scaled)
rfm["PC1"], rfm["PC2"] = coords[:, 0], coords[:, 1]

rfm.to_csv("/home/claude/customer_segmentation/segmented_customers.csv", index=False)
print(f"\nSaved segmented_customers.csv with {rfm['Cluster'].nunique()} clusters")
print(rfm.groupby("Cluster")[numeric_features].mean().round(1))
