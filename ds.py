# Cleaning pipeline with before/after 10-row display
# Run in a notebook. Adjust PATH if file berada di lokasi lain.
from pathlib import Path
import pandas as pd
import numpy as np
from IPython.display import display, Markdown

DATA_PATH = Path("ecommerce_10000.csv")  # ganti sesuai lokasi
assert DATA_PATH.exists(), f"File not found: {DATA_PATH}"

pd.set_option("display.max_columns", 200)
pd.set_option("display.width", 200)

df = pd.read_csv(DATA_PATH, low_memory=False)
orig_df = df.copy(deep=True)

def show(title, dframe):
    display(Markdown(f"**{title} (first 10 rows)**"))
    display(dframe.head(10))

# helper untuk snapshot sebelum/after
def step(name, func):
    global df
    before = df.copy(deep=True)
    show(f"Before - {name}", before)
    df = func(before.copy(deep=True))
    show(f"After - {name}", df)
    print("\n")

# 1. Standardize column names
def f_standardize_cols(d):
    d.columns = [c.strip().lower().replace(" ", "_") for c in d.columns]
    return d

# 2. Drop exact duplicate rows
def f_drop_duplicates(d):
    d = d.drop_duplicates(keep="first").reset_index(drop=True)
    return d

# 3. Trim whitespace and collapse multi spaces in object columns
def f_trim_strings(d):
    obj_cols = d.select_dtypes(include=['object']).columns.tolist()
    for c in obj_cols:
        d[c] = d[c].astype(str).str.strip().replace({'nan': np.nan})
        # collapse multiple internal spaces
        d[c] = d[c].where(d[c].notna(), np.nan)
        d[c] = d[c].astype(str).str.replace(r'\s+', ' ', regex=True).replace({'nan': np.nan})
    return d

# 4. Parse order_date if present
def f_parse_dates(d):
    if 'order_date' in d.columns:
        d['order_date_parsed'] = pd.to_datetime(d['order_date'], errors='coerce', infer_datetime_format=True)
        d['order_year'] = d['order_date_parsed'].dt.year
        d['order_month'] = d['order_date_parsed'].dt.month
        d['order_day'] = d['order_date_parsed'].dt.day
        d['order_weekday'] = d['order_date_parsed'].dt.day_name()
    return d

# 5. Clean price and quantity
def f_clean_price_quantity(d):
    # find candidate price and quantity columns
    price_cols = [c for c in d.columns if 'price' in c]
    qty_cols = [c for c in d.columns if 'qty' in c or 'quantity' in c]
    if price_cols:
        pcol = price_cols[0]
        d['price_raw'] = d[pcol]
        # remove non-number chars (keep dot and minus)
        d['price'] = d[pcol].astype(str).str.replace(r'[^0-9\.\-]', '', regex=True)
        d['price'] = d['price'].replace('', np.nan)
        d['price'] = pd.to_numeric(d['price'], errors='coerce')
    if qty_cols:
        qcol = qty_cols[0]
        d['quantity_raw'] = d[qcol]
        d['quantity'] = pd.to_numeric(d[qcol], errors='coerce').fillna(0).astype(int)
    if 'price' in d.columns and 'quantity' in d.columns:
        d['total_price'] = d['price'] * d['quantity']
    return d

# 6. Fill missing values (price by median per product_id; category/brand by mode; customer_id -> 'unknown')
def f_fill_missing(d):
    if 'price' in d.columns:
        if 'product_id' in d.columns:
            med_by_prod = d.groupby('product_id')['price'].median().to_dict()
            d['price'] = d.apply(lambda r: med_by_prod.get(r['product_id'], r['price']) if pd.isna(r['price']) else r['price'], axis=1)
        d['price'] = d['price'].fillna(d['price'].median())
    for col in ['category', 'brand']:
        if col in d.columns and 'product_id' in d.columns:
            mode_by_prod = d.groupby('product_id')[col].agg(lambda s: s.mode().iloc[0] if not s.mode().empty else np.nan).to_dict()
            d[col] = d.apply(lambda r: mode_by_prod.get(r['product_id'], r[col]) if pd.isna(r.get(col)) else r[col], axis=1)
    if 'customer_id' in d.columns:
        d['customer_id'] = d['customer_id'].fillna('unknown')
    return d

# 7. Flag and remove invalid rows (price <=0 or quantity <=0)
def f_flag_remove_invalid(d):
    d['invalid_flag'] = False
    if 'quantity' in d.columns:
        d.loc[d['quantity'] <= 0, 'invalid_flag'] = True
    if 'price' in d.columns:
        d.loc[(d['price'] <= 0) | (d['price'].isna()), 'invalid_flag'] = True
    # Keep only valid rows (option: keep flagged rows instead of dropping)
    valid = d[~d['invalid_flag']].reset_index(drop=True)
    # attach count removed for reference in notebook output
    removed = d['invalid_flag'].sum()
    print(f"Removed {removed} invalid rows (flagged).")
    return valid

# 8. Standardize casing (title case)
def f_standardize_casing(d):
    for c in ['category', 'brand', 'product_name']:
        if c in d.columns:
            d[c] = d[c].astype(str).where(d[c].notna(), np.nan)
            d[c] = d[c].str.title().replace({'Nan': np.nan})
    return d

# Execute steps, showing before/after 10 rows each
step("Standardize column names", f_standardize_cols)
step("Drop exact duplicates", f_drop_duplicates)
step("Trim whitespace & normalize strings", f_trim_strings)
step("Parse order_date to datetime", f_parse_dates)
step("Clean price & quantity", f_clean_price_quantity)
step("Fill missing values (price/category/brand/customer_id)", f_fill_missing)
step("Flag and remove invalid rows (price<=0 or quantity<=0)", f_flag_remove_invalid)
step("Standardize text fields to title case", f_standardize_casing)

# Final quick summary
display(Markdown("**Final dataset sample (first 10 rows)**"))
display(df.head(10))
print("Final shape:", df.shape)
print("Missing count per column:")
print(df.isna().sum())
