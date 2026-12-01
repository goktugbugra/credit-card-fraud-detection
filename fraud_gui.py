import tkinter as tk
from tkinter import messagebox
import joblib
import pandas as pd
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"
model = joblib.load(MODELS_DIR / "gui_fraud_model.pkl")
scaler = joblib.load(MODELS_DIR / "gui_scaler.pkl")

def predict_fraud():
    try:
        amount = float(entry_amount.get())
        age = float(entry_age.get())
        credit = float(entry_credit.get())

        # V14'ü kullanıcıdan istemiyoruz, 0 kabul ediyoruz (ortalama civarı)
        X = pd.DataFrame(
            [[amount, age, credit, 0]],
            columns=["Amount", "age", "credit_score", "V14"]
        )

        # Ölçekleme
        X_scaled = scaler.transform(X)

        # Model tabanlı olasılık
        proba = model.predict_proba(X_scaled)[0, 1]  # fraud olasılığı

        # 1) Model eşiği
        model_flag = proba >= 0.4

        # 2) Kural tabanlı kontrol: çok yüksek tutar + düşük kredi skoru
        rule_flag = (amount > 10000 and credit < 400)

        # 3) Hibrit karar: model veya kural FRAUD diyorsa FRAUD
        is_fraud = model_flag or rule_flag

        if is_fraud:
            messagebox.showwarning(
                "Sonuç",
                f"⚠ FRAUD (Şüpheli İşlem)\nFraud olasılığı (model): {proba:.2%}"
            )
        else:
            messagebox.showinfo(
                "Sonuç",
                f"✔ NORMAL İşlem\nFraud olasılığı (model): {proba:.2%}"
            )

    except ValueError:
        messagebox.showerror("Hata", "Lütfen tüm alanları sayısal olarak giriniz!")
    except Exception as e:
        messagebox.showerror("Hata", f"Beklenmeyen hata: {e}")

# ----- TKINTER ARAYÜZÜ -----
window = tk.Tk()
window.title("Fraud Detection Paneli")
window.geometry("330x250")

tk.Label(window, text="İşlem Tutarı (Amount)").pack()
entry_amount = tk.Entry(window)
entry_amount.pack()

tk.Label(window, text="Müşteri Yaşı (Age)").pack()
entry_age = tk.Entry(window)
entry_age.pack()

tk.Label(window, text="Kredi Skoru (Credit Score)").pack()
entry_credit = tk.Entry(window)
entry_credit.pack()

tk.Button(window, text="Tahmin Et", command=predict_fraud, bg="lightblue").pack(pady=12)

window.mainloop()
