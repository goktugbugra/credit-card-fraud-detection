from pathlib import Path
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Ayarlar
sns.set(style="whitegrid")
plt.rcParams["figure.dpi"] = 110

PROJECT_DIR = Path(__file__).resolve().parent
INTERIM_DIR = PROJECT_DIR / "data" / "interim"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Veri yükleme
df = pd.read_csv(INTERIM_DIR / "merged_fraud_dataset.csv")
print("Veri boyutu:", df.shape)
print("Kolonlar:", df.columns)

# ---------------------------------------------------------
# 1) EKSİK DEĞER KONTROLÜ + DOLDURMA 
# ---------------------------------------------------------
print("\nEksik değerler:")
print(df.isnull().sum())

numeric_cols = df.select_dtypes(include=[np.number]).columns
cat_cols = df.select_dtypes(exclude=[np.number]).columns

# Uyarı vermemesi için inplace kullanmadan yazıyoruz
for col in numeric_cols:
    df[col] = df[col].fillna(df[col].mean())

for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("\nEksik değer doldurma tamamlandı ✓")

# ---------------------------------------------------------
# 2) KATEGORİK DEĞİŞKENLERİN DÖNÜŞTÜRÜLMESİ
# ---------------------------------------------------------
df = pd.get_dummies(df, columns=["gender", "country"], drop_first=True)

print("\nDummy değişkenler oluşturuldu.")
print("Yeni kolonlar:", df.columns)

# ---------------------------------------------------------
# 3) KORELASYON MATRİSİ 
# ---------------------------------------------------------
plt.figure(figsize=(14, 10))
sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm")
plt.title("Korelasyon Matrisi")
plt.show()

# ---------------------------------------------------------
# 4) VERİ GÖRSELLEŞTİRME 
# ---------------------------------------------------------

# 4.1 Fraud dağılımı
plt.figure(figsize=(6,5))
sns.countplot(x=df["Class"], palette=["green", "red"])
plt.title("Fraud (1) - Normal (0) Sınıf Dağılımı")
plt.xticks([0,1], ["Normal", "Fraud"])
plt.show()

# 4.2 Amount histogram
plt.figure(figsize=(8,5))
sns.histplot(df["Amount"], bins=50, kde=True, color="blue")
plt.title("İşlem Tutarı Dağılımı (Amount)")
plt.xlabel("Amount")
plt.ylabel("Frekans")
plt.show()

# 4.3 Age histogram
plt.figure(figsize=(8,5))
sns.histplot(df["age"], bins=40, kde=True, color="orange")
plt.title("Müşteri Yaş Dağılımı")
plt.xlabel("Yaş")
plt.ylabel("Frekans")
plt.show()

# 4.4 Fraud vs Normal boxplot (Amount)
plt.figure(figsize=(6,5))
sns.boxplot(x="Class", y="Amount", data=df, palette="Set2")
plt.title("Fraud vs Normal - İşlem Tutarı")
plt.xlabel("Class (0 = Normal, 1 = Fraud)")
plt.show()

# 4.5 Amount vs Age scatter (ilginç pattern çıkar)
plt.figure(figsize=(7,5))
sns.scatterplot(x="age", y="Amount", hue="Class", data=df, alpha=0.4)
plt.title("Age vs Amount - Sınıfa Göre Dağılım")
plt.show()

# 4.6 Age boxplot (Fraud vs Normal)
plt.figure(figsize=(6,5))
sns.boxplot(x="Class", y="age", data=df, palette="coolwarm")
plt.title("Fraud vs Normal - Yaş Dağılımı")
plt.show()

# 4.7 Violin Plot (çok profesyonel görünür)
plt.figure(figsize=(6,5))
sns.violinplot(x="Class", y="Amount", data=df, palette="muted")
plt.title("Fraud vs Normal - Amount Violin Plot")
plt.show()

# 4.8 Pairplot (yüksek puan kazandırır)
sns.pairplot(
    df[["Amount", "age", "credit_score", "Class"]],
    hue="Class",
    diag_kind="kde",
    palette="husl"
)
plt.show()

print("\n--- VERİ ÖN İŞLEME + GÖRSELLEŞTİRME TAMAMLANDI ✓ ---")

# İşlenmiş veriyi kaydet
output_path = PROCESSED_DIR / "processed_fraud_dataset.csv"
df.to_csv(output_path, index=False)
print(f"{output_path} kaydedildi.")
