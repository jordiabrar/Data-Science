# visualisasi_ecommerce.py
# Jalankan di environment dengan pandas, matplotlib terpasang.
# Pastikan file berada di /mnt/data/ecommerce_10000.csv atau ubah file_path sesuai lokasi.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

file_path = "ecommerce_10000.csv"
if not os.path.exists(file_path):
    raise FileNotFoundError(f"Dataset not found at {file_path}")

df = pd.read_csv(file_path, low_memory=False)

# Tampilkan info singkat
print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())
print("\nPreview 5 baris:")
print(df.head(5).to_string(index=False))

# Coba deteksi kolom tanggal
date_col = None
for c in df.columns:
    if c.lower() in ("invoicedate", "invoice_date", "orderdate", "order_date", "date", "transactiondate", "transaction_date"):
        date_col = c
        break

if date_col:
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
else:
    # coba infer
    for c in df.columns:
        if df[c].dtype == object:
            tmp = pd.to_datetime(df[c], errors='coerce')
            if tmp.notna().sum() > 0.1 * len(df):
                date_col = c
                df[c] = tmp
                break

# Mapping kolom umum untuk memudahkan
colmap = {}
for c in df.columns:
    lc = c.lower()
    if lc in ("quantity", "qty"): colmap['Quantity'] = c
    if lc in ("unitprice", "price", "unit_price"): colmap['UnitPrice'] = c
    if lc in ("revenue", "total", "totalamount", "amount", "sales"): colmap['Revenue'] = c
    if lc in ("country",): colmap['Country'] = c
    if lc in ("invoice", "invoiceno", "invoice_no", "orderid", "order_id"): colmap['InvoiceNo'] = c
    if lc in ("customerid", "customer_id", "customer"): colmap['CustomerID'] = c
    if lc in ("product", "productname", "description", "item"): colmap['Product'] = c
    if lc in ("category", "productcategory", "categoryname"): colmap['Category'] = c
    if lc in ("date", "invoicedate", "orderdate"): colmap['Date'] = c

print("Detected mapping:", colmap)

# Buat kolom revenue jika tidak ada: UnitPrice * Quantity
rev_col = None
if 'Revenue' in colmap:
    rev_col = colmap['Revenue']
else:
    if 'UnitPrice' in colmap and 'Quantity' in colmap:
        df['Revenue_calc'] = pd.to_numeric(df[colmap['UnitPrice']], errors='coerce') * pd.to_numeric(df[colmap['Quantity']], errors='coerce')
        rev_col = 'Revenue_calc'

# Pastikan tipe numerik untuk price dan quantity bila ada
if 'UnitPrice' in colmap:
    df['UnitPrice_num'] = pd.to_numeric(df[colmap['UnitPrice']], errors='coerce')
if 'Quantity' in colmap:
    df['Quantity_num'] = pd.to_numeric(df[colmap['Quantity']], errors='coerce')

# 1) Time series monthly revenue
if date_col and rev_col:
    ts = df.dropna(subset=[date_col, rev_col]).copy()
    ts.set_index(date_col, inplace=True)
    monthly = ts[rev_col].resample('M').sum()
    plt.figure(figsize=(10,4))
    plt.plot(monthly.index, monthly.values)
    plt.title("Monthly revenue time series")
    plt.xlabel("Month")
    plt.ylabel("Revenue")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
else:
    print("Tidak cukup data untuk time series revenue (kolom tanggal atau revenue tidak terdeteksi).")

# 2) Top 10 categories by revenue
if 'Category' in colmap and rev_col:
    cat_rev = df.groupby(colmap['Category'])[rev_col].sum().sort_values(ascending=False).head(10)
    plt.figure(figsize=(10,5))
    plt.bar(cat_rev.index.astype(str), cat_rev.values)
    plt.xticks(rotation=45, ha='right')
    plt.title("Top 10 Categories by Revenue")
    plt.xlabel("Category")
    plt.ylabel("Revenue")
    plt.tight_layout()
    plt.show()
else:
    print("Kolom kategori atau revenue tidak ditemukan.")

# 3) Top 10 countries by number of orders
if 'Country' in colmap and 'InvoiceNo' in colmap:
    orders = df.dropna(subset=[colmap['InvoiceNo'], colmap['Country']])
    country_counts = orders.groupby(colmap['Country'])[colmap['InvoiceNo']].nunique().sort_values(ascending=False).head(10)
    plt.figure(figsize=(10,5))
    plt.bar(country_counts.index.astype(str), country_counts.values)
    plt.xticks(rotation=45, ha='right')
    plt.title("Top 10 Countries by Number of Orders")
    plt.xlabel("Country")
    plt.ylabel("Number of Orders")
    plt.tight_layout()
    plt.show()
else:
    print("Kolom Country atau InvoiceNo tidak lengkap.")

# 4) Unit price distribution (histogram trimmed at 99th percentile untuk mengurangi outlier)
if 'UnitPrice' in colmap:
    prices = df['UnitPrice_num'].dropna()
    upper = prices.quantile(0.99)
    prices_clip = prices[prices <= upper]
    plt.figure(figsize=(8,4))
    plt.hist(prices_clip, bins=40)
    plt.title("Unit Price Distribution (trimmed at 99th percentile)")
    plt.xlabel("Unit Price")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()
else:
    print("UnitPrice tidak ditemukan.")

# 5) Scatter: UnitPrice vs Quantity, size by revenue
if 'UnitPrice' in colmap and 'Quantity' in colmap:
    sc = df.dropna(subset=['UnitPrice_num', 'Quantity_num']).copy()
    sc['Revenue_point'] = sc['UnitPrice_num'] * sc['Quantity_num']
    if len(sc) > 2000:
        sc_plot = sc.sample(2000, random_state=42)
    else:
        sc_plot = sc
    plt.figure(figsize=(8,6))
    plt.scatter(sc_plot['UnitPrice_num'], sc_plot['Quantity_num'],
                s=(sc_plot['Revenue_point'] / (sc_plot['Revenue_point'].max()+1) * 200) + 5,
                alpha=0.6)
    plt.xscale('symlog' if (sc_plot['UnitPrice_num'] <= 0).any() else 'linear')
    plt.title("Scatter: Unit Price vs Quantity (size ~ revenue)")
    plt.xlabel("Unit Price")
    plt.ylabel("Quantity")
    plt.tight_layout()
    plt.show()
else:
    print("UnitPrice atau Quantity tidak tersedia untuk scatter plot.")

print("Selesai. Jika mau grafik tambahan (cohort, RFM, lifetime value), saya tambahkan.")
