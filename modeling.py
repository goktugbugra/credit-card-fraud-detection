from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import (
    train_test_split,
    learning_curve,
    cross_val_score,
    RandomizedSearchCV
)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import joblib

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

# İşlenmiş veriyi yükle
df = pd.read_csv(PROJECT_DIR / "data" / "processed" / "processed_fraud_dataset.csv")

print("Veri boyutu:", df.shape)

# ---------------------------------------
# 1) Feature / Target ayırma
# ---------------------------------------
X = df.drop(["Class"], axis=1)
y = df["Class"]

# ---------------------------------------
# 2) Standardizasyon
# ---------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------------------------------
# 3) Train-Test Split
# ---------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42
)

print("Train size:", len(X_train))
print("Test size:", len(X_test))

# ---------------------------------------
# 4) SMOTE Uygulama (Dengesiz veri çözümü)
# ---------------------------------------
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

print("\nSMOTE sonrası sınıf dağılımı:")
print(y_train_res.value_counts())

# ---------------------------------------
# 5) Random Forest için HİPERPARAMETRE OPTİMİZASYONU (RandomizedSearchCV)
# ---------------------------------------
rf_base = RandomForestClassifier(random_state=42)

param_dist = {
    "n_estimators": [80, 120, 160, 200],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", None]
}

print("\nRandom Forest için hiperparametre optimizasyonu (RandomizedSearchCV) başlıyor...")
random_search = RandomizedSearchCV(
    rf_base,
    param_distributions=param_dist,
    n_iter=15,           # 15 farklı kombinasyon dene
    cv=3,                # 3-fold CV
    scoring="roc_auc",   # AUC'ya göre en iyiyi seç
    n_jobs=-1,           # Tüm çekirdekleri kullan
    random_state=42,
    verbose=1
)

# Burada TÜM SMOTE sonrası train verisini kullanıyoruz
random_search.fit(X_train_res, y_train_res)

print("\nEn iyi AUC skoru (CV):", random_search.best_score_)
print("En iyi parametreler:", random_search.best_params_)

best_rf = random_search.best_estimator_

# ---------------------------------------
# 6) MODELLER (3 teknik)
# ---------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=200),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": best_rf  # hiperparametreleri optimize edilmiş RF
}

results = {}

for name, model in models.items():
    print(f"\n--- {name} ---")
    model.fit(X_train_res, y_train_res)
    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion Matrix:\n", cm)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    print(f"AUC: {auc}")

    results[name] = auc

    # ROC Curve (her model için)
    fpr, tpr, _ = roc_curve(y_test, model.predict_proba(X_test)[:, 1])
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

# ---------------------------------------
# 7) ROC Grafik Çizimi
# ---------------------------------------
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Karşılaştırması")
plt.legend()
plt.show()

# ---------------------------------------
# 8) OVERFITTING ANALİZİ (Random Forest için)
# ---------------------------------------
print("\n--- OVERFITTING ANALİZİ (Random Forest) ---")

rf_model = models["Random Forest"]  # en iyi RF modelimiz

# 8.1 Train vs Test Accuracy
train_acc = rf_model.score(X_train_res, y_train_res)   # SMOTE sonrası train
test_acc = rf_model.score(X_test, y_test)              # orijinal test

print(f"Train Accuracy: {train_acc:.4f}")
print(f"Test  Accuracy: {test_acc:.4f}")

if train_acc - test_acc > 0.05:
    print("⚠ Yorum: Model train verisinde teste göre belirgin derecede daha iyi - overfitting riski var.")
else:
    print("✔ Yorum: Train ve test başarıları birbirine yakın - ciddi overfitting görünmüyor.")

# 8.2 Learning Curve (öğrenme eğrisi)
train_sizes, train_scores, test_scores = learning_curve(
    rf_model,
    X_scaled,  # tüm scaled veri
    y,
    cv=5,
    scoring='accuracy',
    train_sizes=np.linspace(0.1, 1.0, 5),
    n_jobs=-1
)

train_scores_mean = np.mean(train_scores, axis=1)
test_scores_mean = np.mean(test_scores, axis=1)

plt.figure(figsize=(8, 6))
plt.plot(train_sizes, train_scores_mean, marker='o', label="Train Accuracy")
plt.plot(train_sizes, test_scores_mean, marker='s', label="Validation Accuracy")
plt.title("Random Forest Learning Curve")
plt.xlabel("Eğitim Veri Boyutu")
plt.ylabel("Accuracy")
plt.grid(True)
plt.legend()
plt.show()

# 8.3 Cross-Validation (10-fold CV)
cv_scores = cross_val_score(rf_model, X_scaled, y, cv=10, scoring='accuracy', n_jobs=-1)
print("\n10-Fold CV Accuracy Scores:", cv_scores)
print(f"CV Mean: {cv_scores.mean():.4f}")
print(f"CV Std : {cv_scores.std():.4f}")

if cv_scores.std() > 0.03:
    print("⚠ Yorum: Farklı veri parçalarında performans değişken - model biraz dengesiz (overfitting/underfitting olabilir).")
else:
    print("✔ Yorum: Farklı katlamalarda performans benzer - model stabil görünüyor.")

# ---------------------------------------
# 9) MODEL VE SCALER KAYDETME
# ---------------------------------------
joblib.dump(models["Random Forest"], MODELS_DIR / "fraud_model.pkl")
print("Model kaydedildi: models/fraud_model.pkl")

joblib.dump(scaler, MODELS_DIR / "scaler.pkl")
print("Scaler kaydedildi: models/scaler.pkl")

# ---------------------------------------
# 10) SONUÇ ÖZETİ
# ---------------------------------------
print("\nModel AUC Sonuçları:")
for m, score in results.items():
    print(f"{m}: {score:.3f}")
