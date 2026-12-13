# PostgreSQL ile Müşteri Kaybı Tahmini

Bu proje, bir telekomünikasyon müşterisinin aboneliğini sonlandırıp sonlandırmayacağını tahmin eder. Python uygulaması müşteri verilerini SQL sorgusuyla PostgreSQL’den okur, lojistik regresyon modelini eğitir ve test sonuçlarını tekrar veritabanına kaydeder.

## Veri ve yöntem

- Veri kaynağı: [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- Veritabanı: PostgreSQL 18, `churn_project`
- Girdi tablosu: `public.customers` (7.043 müşteri)
- Hedef değişken: `churn` (`Yes` veya `No`)
- Model girdileri: abonelik süresi, aylık ücret, sözleşme türü, internet hizmeti ve ödeme yöntemi

Veriler, sınıf oranları korunarak %80 eğitim ve %20 test olarak ayrılmıştır. Sayısal değişkenler standartlaştırılmış, kategorik değişkenler One-Hot Encoding ile dönüştürülmüştür. Bu dönüşümler eğitim verisi üzerinde öğrenilmiştir.

## Çalıştırma

Ön koşul: PostgreSQL’de `churn_project` veritabanı oluşturulmuş ve müşteri verileri `public.customers` tablosuna aktarılmış olmalıdır. Uygulama `localhost:5432` adresine `postgres` kullanıcısıyla bağlanır.

Proje klasöründe aşağıdaki komutları çalıştırın:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train_churn.py
```

Program çalışırken PostgreSQL parolasını ister. Eğitim ve test tamamlandığında, her test müşterisinin gerçek sınıfı ve model tahmini `public.predictions` tablosuna kaydedilir.

## Sonuçlar

1.409 müşteriden oluşan test kümesinde doğruluk %79’dur. Aboneliğini sonlandıran müşteriler için (`Yes`) kesinlik %63, duyarlılık %50 ve F1 skoru %56’dır. Model, gerçekten ayrılan müşterilerin yaklaşık yarısını tespit etmiştir.

Kaydedilen sonuçları incelemek için:

```sql
SELECT customer_id, actual_churn, predicted_churn
FROM public.predictions
ORDER BY customer_id
LIMIT 10;
```

Çalışan uygulamanın demo videosu bu depodaki `Ekran Kaydı` adlı dosyadadır.
