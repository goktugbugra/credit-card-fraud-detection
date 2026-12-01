from pathlib import Path
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)
df = pd.read_csv(PROJECT_DIR / "data" / "processed" / "processed_fraud_dataset.csv")

# Etkili fraud feature'ları dahil ettik
X = df[["Amount", "age", "credit_score", "V14"]]  
y = df["Class"]

# Boş değerler varsa doldur
X["V14"].fillna(X["V14"].median(), inplace=True)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# SMOTE
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train_scaled, y_train)

print("SMOTE sonrası:", y_train_res.value_counts())

# Model
model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42
)
model.fit(X_train_res, y_train_res)

# Kaydet
joblib.dump(model, MODELS_DIR / "gui_fraud_model.pkl")
joblib.dump(scaler, MODELS_DIR / "gui_scaler.pkl")

print("GUI modeli başarıyla kaydedildi!")
