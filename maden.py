from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
INTERIM_DIR = PROJECT_DIR / "data" / "interim"
INTERIM_DIR.mkdir(parents=True, exist_ok=True)

# 2) VERİ SETLERİNİ OKU
df_fraud = pd.read_csv(RAW_DIR / "creditcard.csv")
df_cust = pd.read_csv(RAW_DIR / "BankCustomerChurnPrediction.csv")

print("Fraud veri boyutu:", df_fraud.shape)
print("Customer veri boyutu:", df_cust.shape)

print("\nCustomer kolonları:")
print(df_cust.columns)

# 3) DOĞRU ID KOLONUNU YAZALIM
id_col = "customer_id"

# Kontrol edelim
if id_col not in df_cust.columns:
    raise ValueError(f"{id_col} sütunu customer datasında yok!")

# 4) FRAUD VERİSİNE RASTGELE CUSTOMER_ID ATA
np.random.seed(42)
unique_ids = df_cust[id_col].unique()
df_fraud[id_col] = np.random.choice(unique_ids, size=len(df_fraud), replace=True)

# 5) CUSTOMER DATA'DAN ALINACAK SÜTUNLAR
cust_cols = [
    id_col,
    "credit_score",
    "country",
    "gender",
    "age",
    "tenure",
    "balance",
    "products_number",
    "estimated_salary"
]

# Dataset'te gerçekten var olan kolonları filtrele
cust_cols = [c for c in cust_cols if c in df_cust.columns]
print("\nCustomer datasından alınan kolonlar:", cust_cols)

df_cust_small = df_cust[cust_cols]

# 6) BİRLEŞTİRME
df_merged = df_fraud.merge(df_cust_small, on=id_col, how="left")

print("\nBirleşik veri boyutu:", df_merged.shape)

# 7) KAYDET
output_path = INTERIM_DIR / "merged_fraud_dataset.csv"
df_merged.to_csv(output_path, index=False)
print(f"\n{output_path} KAYDEDİLDİ ✓")
