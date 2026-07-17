# Customer Segmentation Project

A complete, runnable pipeline for segmenting customers using RFM (Recency,
Frequency, Monetary) analysis + K-Means clustering, with visualizations of
each segment's characteristics.

## Files

| File | Purpose |
|---|---|
| `01_generate_data.py` | Generates synthetic transaction data (1,000 customers, ~8,700 orders). **Swap this for `pd.read_csv('your_data.csv')` to use real data.** |
| `02_segment_customers.py` | Builds RFM features, scales them, tests k=2–8 via elbow/silhouette, runs final K-Means |
| `03_visualize.py` | Labels clusters with business names and produces all charts |
| `transactions.csv` | Raw transaction-level data |
| `rfm_features.csv` | One row per customer: Recency, Frequency, Monetary, demographics |
| `segmented_customers.csv` | Final output — every customer with Cluster ID, Segment label, PCA coordinates |
| `segment_summary.csv` | Segment size and revenue contribution |
| `elbow_results.csv` | Inertia/silhouette scores for k=2..8 |

## Methodology

1. **Feature engineering**: Recency (days since last order), Frequency
   (order count), Monetary (total spend), Average Order Value, and Age.
   Frequency/Monetary/AOV are log-transformed to reduce skew, then
   standardized with `StandardScaler`.
2. **Choosing k**: tested k=2 through 8 with both the elbow method
   (inertia) and silhouette score. **k=4 was selected** — it had the
   highest silhouette score (~0.39), indicating well-separated,
   reasonably compact clusters.
3. **Clustering**: `KMeans(n_clusters=4, n_init=10, random_state=42)`.
4. **Visualization**: PCA reduces the feature space to 2D for plotting;
   cluster means are used to assign human-readable segment names.

## Results (on the synthetic dataset)

| Segment | % of Customers | % of Revenue | Profile |
|---|---|---|---|
| **Champions** | 45% | 90% | Frequent, recent, high-spend — the core revenue base |
| **Steady / Value Shoppers** | 19% | 5% | Moderate frequency, lower average order value |
| **At Risk / Dormant** | 20% | 3% | Haven't purchased in a long time, used to be moderate spenders |
| **New / Low-Engagement** | 15% | 2% | Very recent, only 1–2 orders — too early to classify |

This produces a realistic **Pareto pattern** (a minority of customers
driving the large majority of revenue), which is typical of real retail
and e-commerce data.

## Suggested actions per segment

- **Champions**: loyalty/VIP perks, early access, referral incentives —
  protect this revenue base and encourage referrals.
- **Steady / Value Shoppers**: upsell/cross-sell campaigns, bundle deals
  to increase average order value.
- **At Risk / Dormant**: win-back email campaigns, limited-time discounts,
  "we miss you" outreach before they churn completely.
- **New / Low-Engagement**: onboarding nudges, second-purchase incentives,
  welcome series to build habit and move them toward "Steady" or beyond.

## Using your own data

Replace `transactions.csv` with your real transaction export (must contain
at minimum: CustomerID, InvoiceDate, InvoiceNo/OrderID, Quantity,
UnitPrice — demographic columns like Age/Gender/Region/Category are
optional but improve the segment story) and re-run scripts 02 and 03 in
order. No changes to the clustering logic should be needed.

## Requirements

```
pandas, numpy, scikit-learn, matplotlib, seaborn
```
