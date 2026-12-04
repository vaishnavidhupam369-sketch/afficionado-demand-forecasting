"""Creates sample_transactions.csv with the same columns as the Afficionado dataset.
Use only if you don't have the real file. Replace with the real CSV in the app."""
import numpy as np, pandas as pd

rng = np.random.default_rng(42)
stores = {1: ("Lower Manhattan", 1.0), 2: ("Hell's Kitchen", 1.25), 3: ("Astoria", 0.7)}
products = [
    ("Coffee", "Brewed Chai tea", "Morning Sunrise Chai", 3.0), ("Coffee", "Gourmet brewed coffee", "Ethiopia Rg", 2.5),
    ("Coffee", "Barista Espresso", "Latte", 3.75), ("Tea", "Brewed herbal tea", "Peppermint Lg", 3.1),
    ("Bakery", "Scone", "Cranberry Scone", 3.5), ("Bakery", "Biscotti", "Chocolate Chip Biscotti", 2.9),
    ("Drinking Chocolate", "Hot chocolate", "Dark chocolate Lg", 4.5), ("Coffee beans", "Premium Beans", "Jamaican Coffee River", 18.0),
]
hour_w = np.array([0,0,0,0,0,0,.6,1.6,2.0,1.5,1.0,.9,.9,.8,.8,.7,.7,.6,.4,.2,0,0,0,0])
days = pd.date_range("2025-01-01", "2025-06-30")
rows, tid = [], 1
for d in days:
    dow_f = [1.0, 1.0, 1.02, 1.05, 1.15, 1.0, 0.85][d.dayofweek]
    trend = 1 + 0.25 * (d - days[0]).days / len(days)
    for sid, (loc, sf) in stores.items():
        for h in range(24):
            lam = 9 * hour_w[h] * dow_f * trend * sf
            for _ in range(rng.poisson(lam)):
                p = products[rng.choice(len(products), p=[.2,.25,.2,.1,.1,.05,.07,.03])]
                rows.append((tid, d.date(), 2025, f"{h:02d}:{rng.integers(60):02d}:{rng.integers(60):02d}",
                             int(rng.choice([1,1,1,2,3])), p[3], sid, loc, tid % 80 + 1, p[0], p[1], p[2]))
                tid += 1
pd.DataFrame(rows, columns=["transaction_id","transaction_date","year","transaction_time","transaction_qty","unit_price",
    "store_id","store_location","product_id","product_category","product_type","product_detail"]
).to_csv("sample_transactions.csv", index=False)
print("rows:", len(rows))
