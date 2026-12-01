# Kredi Kartı Dolandırıcılığı Tespiti

Kredi kartı işlemlerinde dolandırıcılık tespiti için veri ön işleme, sınıf dengesizliği yönetimi ve model karşılaştırması içeren Python projesi.

## Kapsam

- Eksik değer işlemleri ve kategorik dönüşümler
- SMOTE ile sınıf dengesizliği yönetimi
- Logistic Regression, Decision Tree ve Random Forest karşılaştırması
- ROC/AUC, çapraz doğrulama ve öğrenme eğrisi analizi
- Eğitilmiş modelle çalışan isteğe bağlı Tkinter arayüzü

## Veri ve gizlilik

Ham veri, işlenmiş veri, model dosyaları ve görseller bu repoya dahil değildir. `data/` klasörünü yerelde oluşturup veri setlerini buraya ekleyin. Veri kaynağının lisans koşullarını doğrulayın.

Projede kredi kartı işlem verisine müşteri öznitelikleri rastgele eşleştirilerek sentetik bir zenginleştirme uygulanmıştır. Bu öznitelikler gerçek müşteri ilişkilerini temsil etmez; sonuçlar üretim amaçlı risk skoru olarak kullanılmamalıdır.

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma sırası

1. Kaynak CSV dosyalarını `data/raw/` içine yerleştirin.
2. `python maden.py`
3. `python preprocessing.py`
4. `python modeling.py`
5. İsteğe bağlı GUI modeli için `python train_gui_model.py`, ardından `python fraud_gui.py`
