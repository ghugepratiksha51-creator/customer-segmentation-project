"""
Step 1: Generate a realistic synthetic e-commerce customer transaction dataset.
Replace this step with pd.read_csv('your_data.csv') if you have real data —
the rest of the pipeline expects a transactions table with:
  CustomerID, InvoiceDate, InvoiceNo, Quantity, UnitPrice, Age, Gender, Region
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

N_CUSTOMERS = 1000
today = datetime(2026, 7, 17)

regions = ["North", "South", "East", "West", "Central"]
genders = ["Male", "Female", "Other"]
categories = ["Electronics", "Apparel", "Home & Garden", "Beauty", "Sports", "Groceries", "Books"]

# Build customer profiles first, so behavior correlates with demographics
# (this creates genuinely separable segments rather than pure noise)
customer_profiles = []
for cid in range(1, N_CUSTOMERS + 1):
    age = int(np.clip(np.random.normal(38, 13), 18, 75))
    gender = np.random.choice(genders, p=[0.47, 0.47, 0.06])
    region = np.random.choice(regions)

    # Latent "customer type" drives purchase behavior
    segment_type = np.random.choice(
        ["champion", "loyal", "at_risk", "new", "bargain", "dormant"],
        p=[0.10, 0.20, 0.15, 0.15, 0.20, 0.20]
    )

    if segment_type == "champion":
        n_orders = np.random.poisson(18) + 5
        recency_days = np.random.randint(0, 20)
        avg_order_value = np.random.normal(120, 30)
    elif segment_type == "loyal":
        n_orders = np.random.poisson(10) + 3
        recency_days = np.random.randint(0, 45)
        avg_order_value = np.random.normal(80, 20)
    elif segment_type == "at_risk":
        n_orders = np.random.poisson(8) + 2
        recency_days = np.random.randint(120, 250)
        avg_order_value = np.random.normal(90, 25)
    elif segment_type == "new":
        n_orders = np.random.randint(1, 3)
        recency_days = np.random.randint(0, 30)
        avg_order_value = np.random.normal(60, 20)
    elif segment_type == "bargain":
        n_orders = np.random.poisson(6) + 2
        recency_days = np.random.randint(10, 90)
        avg_order_value = np.random.normal(25, 8)
    else:  # dormant
        n_orders = np.random.randint(1, 4)
        recency_days = np.random.randint(250, 400)
        avg_order_value = np.random.normal(50, 15)

    n_orders = max(1, n_orders)
    avg_order_value = max(5, avg_order_value)

    customer_profiles.append({
        "CustomerID": cid,
        "Age": age,
        "Gender": gender,
        "Region": region,
        "n_orders": n_orders,
        "recency_days": recency_days,
        "avg_order_value": avg_order_value,
        "true_segment": segment_type,  # kept aside for validation only, not used in clustering
    })

profiles_df = pd.DataFrame(customer_profiles)

# Expand into transaction-level rows
rows = []
invoice_counter = 100000
for _, p in profiles_df.iterrows():
    last_purchase = today - timedelta(days=int(p.recency_days))
    for i in range(int(p.n_orders)):
        invoice_counter += 1
        days_before_last = np.random.randint(0, 300)
        order_date = last_purchase - timedelta(days=int(days_before_last * i / max(p.n_orders, 1)))
        order_value = max(5, np.random.normal(p.avg_order_value, p.avg_order_value * 0.25))
        qty = np.random.randint(1, 6)
        unit_price = round(order_value / qty, 2)
        category = np.random.choice(categories)
        rows.append({
            "CustomerID": p.CustomerID,
            "InvoiceNo": invoice_counter,
            "InvoiceDate": order_date.strftime("%Y-%m-%d"),
            "Quantity": qty,
            "UnitPrice": unit_price,
            "Category": category,
            "Age": p.Age,
            "Gender": p.Gender,
            "Region": p.Region,
        })

transactions = pd.DataFrame(rows)
transactions.to_csv("/home/claude/customer_segmentation/transactions.csv", index=False)
profiles_df.to_csv("/home/claude/customer_segmentation/true_profiles_reference.csv", index=False)

print(f"Generated {len(transactions)} transactions for {N_CUSTOMERS} customers")
print(transactions.head())
