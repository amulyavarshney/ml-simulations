"""Builds the table of 5,852 customers used by the clustering pages from the UCI Online Retail II data.
Source: Chen, D. (2019). Online Retail II. UCI Machine Learning Repository. https://doi.org/10.24432/C5CG6D (CC BY 4.0).
Usage:  python3 tests/build_retail_customers.py <online_retail_II as one csv with all rows> <output retail_customers.csv>
(then python3 tests/make_retail_data.py retail_customers.csv writes assets/data/retail.js). Needs numpy and pandas."""
import sys
import numpy as np
import pandas as pd

ALL6 = ["recency", "frequency", "monetary", "items", "aov", "tenure"]


def build_customers(raw_csv):
    d = pd.read_csv(raw_csv, parse_dates=["InvoiceDate"])
    d["Invoice"] = d["Invoice"].astype(str); d["StockCode"] = d["StockCode"].astype(str)
    d = d.dropna(subset=["Customer ID"])                                   # guests have no id: cannot be segmented
    ok = (~d.Invoice.str.startswith("C")) & (d.Quantity > 0) & (d.Price > 0) & d.StockCode.str.match(r"^\d{5}")  # real sales of real products
    s = d[ok].copy(); s["amt"] = s.Quantity * s.Price; s["Customer ID"] = s["Customer ID"].astype(int)
    ref = s.InvoiceDate.max().normalize() + pd.Timedelta(days=1)
    g = s.groupby("Customer ID")
    c = pd.DataFrame({"recency": (ref - g.InvoiceDate.max()).dt.days, "frequency": g.Invoice.nunique(), "monetary": g.amt.sum().round(2),
                      "items": g.StockCode.nunique(), "tenure": (ref - g.InvoiceDate.min()).dt.days})
    c["aov"] = (c.monetary / c.frequency).round(2)
    return c.reset_index().rename(columns={"Customer ID": "customer_id"})[["customer_id"] + ALL6]


if __name__ == "__main__":
    build_customers(sys.argv[1]).to_csv(sys.argv[2], index=False); print("written", sys.argv[2])
