
# PostgreSQL ile Müşteri Kaybı Tahmini

## Projenin Amacı

Bu proje, telekomünikasyon müşterilerinin aboneliklerini sonlandırma olasılığını makine öğrenmesi yöntemleriyle tahmin etmektedir.

## Kullanılan Teknolojiler

- Python
- PostgreSQL 18
- Pandas
- NumPy
- Scikit-learn
- Psycopg

## Veri Seti

- Veri kaynağı: Telco Customer Churn
- Toplam müşteri sayısı: 7043
- Eğitim verisi: %80
- Test verisi: %20
- Test müşteri sayısı: 1409
- Veritabanı: churn_project

## Model Geliştirme

Orijinal lojistik regresyon modeli, genişletilmiş lojistik regresyon ve HistGradientBoosting modelleri karşılaştırılmıştır.

Model seçiminde çapraz doğrulama (Cross Validation) yöntemi kullanılmıştır.

Seçilen model: Expanded Logistic Regression.

## Model Performansı

| Metrik | Eski Model | Yeni Model |
|---|---:|---:|
| Accuracy | %79.06 | %79.99 |
| Precision (Yes) | %63.3 | %66.0 |
| Recall (Yes) | %50.3 | %50.8 |
| F1 Score (Yes) | %56.0 | %57.4 |

## Confusion Matrix

| Gerçek / Tahmin | No | Yes |
|---|---:|---:|
| No | 937 | 98 |
| Yes | 184 | 190 |

## Kurulum ve Çalıştırma

PostgreSQL üzerinde churn_project veritabanı oluşturulmalı ve müşteri verileri public.customers tablosuna aktarılmalıdır.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_churn.py
```

## SQL Sorgusu

```sql
SELECT customer_id, actual_churn, predicted_churn
FROM public.predictions
ORDER BY customer_id
LIMIT 10;
```

## Sonuç

Geliştirilen model yaklaşık %80 doğruluk oranına ulaşmıştır. Test edilen 1409 müşterinin tahmin sonuçları PostgreSQL veritabanına başarıyla kaydedilmiştir.

Modelin müşteri kaybını tespit etme performansı geliştirilmiş olmakla birlikte, Recall değerinin daha fazla iyileştirilmesi mümkündür.

## Öğrenci Bilgileri

- Ad Soyad: Zeynelabidin Koca
- Öğrenci Numarası: 240411938
- Ders: Veritabanı Yönetim Sistemleri
