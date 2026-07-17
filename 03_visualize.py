"""
Step 3: Visualize clusters and their key characteristics.
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 130

rfm = pd.read_csv("/home/claude/customer_segmentation/segmented_customers.csv")
elbow = pd.read_csv("/home/claude/customer_segmentation/elbow_results.csv")

# Assign readable business labels based on RFM profile ranking
means = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
r_rank = means["Recency"].rank(ascending=True)
f_rank = means["Frequency"].rank(ascending=False)
m_rank = means["Monetary"].rank(ascending=False)
combined_rank = (r_rank + f_rank + m_rank) / 3

label_map = {}
n_clusters = len(means)
for c in means.index:
    if means.loc[c, "Recency"] >= means["Recency"].quantile(0.75) and f_rank[c] > n_clusters / 2:
        label_map[c] = "At Risk / Dormant"
    elif combined_rank[c] == combined_rank.min():
        label_map[c] = "Champions"
    elif means.loc[c, "Frequency"] <= means["Frequency"].quantile(0.33) and means.loc[c, "Recency"] <= means["Recency"].median():
        label_map[c] = "New / Low-Engagement"
    else:
        label_map[c] = "Steady / Value Shoppers"

rfm["Segment"] = rfm["Cluster"].map(label_map)
rfm.to_csv("/home/claude/customer_segmentation/segmented_customers.csv", index=False)

palette = sns.color_palette("Set2", n_colors=rfm["Cluster"].nunique())

# ---- 1. Elbow / silhouette plot ----
fig, ax1 = plt.subplots(figsize=(7, 4.5))
ax2 = ax1.twinx()
ax1.plot(elbow["k"], elbow["inertia"], marker="o", color="#4C72B0", label="Inertia (elbow)")
ax2.plot(elbow["k"], elbow["silhouette"], marker="s", color="#DD8452", label="Silhouette score")
ax1.set_xlabel("Number of clusters (k)")
ax1.set_ylabel("Inertia", color="#4C72B0")
ax2.set_ylabel("Silhouette score", color="#DD8452")
ax1.set_title("Choosing the Optimal Number of Clusters")
fig.tight_layout()
fig.savefig("/home/claude/customer_segmentation/01_elbow_silhouette.png")
plt.close(fig)

# ---- 2. PCA scatter of segments ----
fig, ax = plt.subplots(figsize=(7, 5.5))
for i, seg in enumerate(sorted(rfm["Segment"].unique())):
    sub = rfm[rfm["Segment"] == seg]
    ax.scatter(sub["PC1"], sub["PC2"], label=seg, alpha=0.6, s=25, color=palette[i % len(palette)])
ax.set_xlabel("Principal Component 1")
ax.set_ylabel("Principal Component 2")
ax.set_title("Customer Segments (PCA Projection)")
ax.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left")
fig.tight_layout()
fig.savefig("/home/claude/customer_segmentation/02_pca_segments.png")
plt.close(fig)

# ---- 3. RFM profile per segment (bar chart, standardized for comparability) ----
profile = rfm.groupby("Segment")[["Recency", "Frequency", "Monetary", "AvgOrderValue", "Age"]].mean()
profile_norm = (profile - profile.min()) / (profile.max() - profile.min())

fig, ax = plt.subplots(figsize=(9, 5))
profile_norm.T.plot(kind="bar", ax=ax, color=palette)
ax.set_title("Segment Profiles (normalized 0-1 for comparison)")
ax.set_ylabel("Normalized value")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left")
fig.tight_layout()
fig.savefig("/home/claude/customer_segmentation/03_segment_profiles.png")
plt.close(fig)

# ---- 4. Segment size + revenue contribution ----
seg_summary = rfm.groupby("Segment").agg(
    Customers=("CustomerID", "count"),
    TotalRevenue=("Monetary", "sum"),
).reset_index()
seg_summary["PctCustomers"] = (seg_summary["Customers"] / seg_summary["Customers"].sum() * 100).round(1)
seg_summary["PctRevenue"] = (seg_summary["TotalRevenue"] / seg_summary["TotalRevenue"].sum() * 100).round(1)
seg_summary.to_csv("/home/claude/customer_segmentation/segment_summary.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
axes[0].pie(seg_summary["Customers"], labels=seg_summary["Segment"], autopct="%1.0f%%",
            colors=palette, startangle=90)
axes[0].set_title("Share of Customers")
axes[1].pie(seg_summary["TotalRevenue"], labels=seg_summary["Segment"], autopct="%1.0f%%",
            colors=palette, startangle=90)
axes[1].set_title("Share of Revenue")
fig.suptitle("Customers vs. Revenue Contribution by Segment")
fig.tight_layout()
fig.savefig("/home/claude/customer_segmentation/04_customers_vs_revenue.png")
plt.close(fig)

# ---- 5. Category preference heatmap by segment ----
tx = pd.read_csv("/home/claude/customer_segmentation/transactions.csv")
tx = tx.merge(rfm[["CustomerID", "Segment"]], on="CustomerID")
cat_pref = pd.crosstab(tx["Segment"], tx["Category"], normalize="index") * 100

fig, ax = plt.subplots(figsize=(9, 4.5))
sns.heatmap(cat_pref, annot=True, fmt=".0f", cmap="YlGnBu", cbar_kws={"label": "% of purchases"}, ax=ax)
ax.set_title("Category Preference by Segment (%)")
fig.tight_layout()
fig.savefig("/home/claude/customer_segmentation/05_category_preference.png")
plt.close(fig)

print("All visualizations saved.")
print("\nSegment summary:")
print(seg_summary)
print(label_map)
