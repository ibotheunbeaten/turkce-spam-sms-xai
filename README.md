# Türkçe SMS Metinlerinde Açıklanabilir Yapay Zekâ (XAI) Tabanlı Spam Tespiti

**Bilecik Şeyh Edebali Üniversitesi — Fen Fakültesi — İstatistik ve Bilgisayar Bilimleri Bölümü**  
**Ders:** İST441 Doğal Dil İşleme (Dönem Projesi, 2026)  
**Öğretim Üyesi:** Dr. Öğr. Üyesi Rukiye Polattimur  
**Öğrenci:** İbrahim Zerej (13412472228)
**GitHub Deposu:** https://github.com/ibotheunbeaten/turkce-spam-sms-xai

---

## Proje Özeti

Bu çalışmada Türkçe SMS metinlerinde spam tespiti için geleneksel makine öğrenmesi modelleri (Multinomial Naive Bayes, Lojistik Regresyon, Lineer SVM), yapısal özellik mühendisliği (*feature engineering*) ve Türkçe önceden eğitilmiş Transformer mimarisi (**BERTurk**) karşılaştırılmış; modellerin karar mekanizmaları **SHAP** (global) ve **LIME** (yerel) açıklanabilir yapay zekâ (XAI) yöntemleriyle incelenmiştir.

## Veri Seti ve Sürüm Bilgisi

* **Veri Seti:** Turkish SMS Collection — Kaggle Version 1 (Karasoy & Ballı, 2021)
* **Kaynaklar:** [Kaggle](https://www.kaggle.com/datasets/onurkarasoy/turkish-sms-collection) | [GitHub](https://github.com/onrkrsy/TurkishSMS-Collection)
* **Ham Boyut:** 4.751 SMS (2.536 Spam, 2.215 Normal)
* **Ön İşleme Sonrası:** 14 adet birebir tekrar eden kayıt veri sızıntısını önlemek amacıyla çıkarılmış; **4.737 tekil SMS** (%53,28 Spam / %46,72 Normal) elde edilmiştir.
* **Bölme Stratejisi:** Katmanlı (%80 Eğitim: 3.789 SMS / %20 Test: 948 SMS, `random_state=42`). BERTurk ince ayarı için eğitim setinin %10'u (379 SMS) doğrulama seti olarak ayrılmıştır.

## Model Performans Karşılaştırması (Test Seti, n = 948)

| Model | CV / Val F1 | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive Bayes (TF-IDF) | 0.9673 ± 0.0062 | 0.9620 | 0.9383 | 0.9941 | 0.9654 | 0.9992 |
| Lojistik Regresyon (TF-IDF) | 0.9916 ± 0.0020 | 0.9937 | 0.9941 | 0.9941 | 0.9941 | 0.9997 |
| Lineer SVM (TF-IDF) | 0.9938 ± 0.0021 | 0.9937 | 0.9902 | 0.9980 | 0.9941 | 0.9999 |
| Lojistik Regresyon (TF-IDF + Özellik) | 0.9948 ± 0.0015 | 0.9926 | 0.9940 | 0.9921 | 0.9931 | 0.9999 |
| Lineer SVM (TF-IDF + Özellik) | 0.9960 ± 0.0018 | 0.9958 | 0.9980 | 0.9941 | 0.9960 | 1.0000 |
| **BERTurk (`dbmdz/bert-base-turkish-cased`)** | **Val F1: 1.0000** | **0.9989** | **1.0000** | **0.9980** | **0.9990** | **1.0000** |

## Öne Çıkan Bulgular

* **Transformer Üstünlüğü:** İnce ayar yapılmış BERTurk modeli, 948 test SMS'inde yalnızca **1 hata** (0 Yanlış Pozitif, 1 Yanlış Negatif) yaparak en yüksek performansa ulaşmıştır.
* **Yapısal Özellik Katkısı:** Rakam sayısı, karakter uzunluğu, URL varlığı ve para/yüzde sembolü özelliklerinin eklenmesi klasik Lineer SVM modelini %99,58 doğruluğa (0,9960 F1) taşımıştır.
* **SHAP ve LIME Bulguları:** Global SHAP analizinde en belirleyici özellikler *Rakam Sayısı* (4,285), *Karakter Uzunluğu* (3,859) ve *URL Varlığı* (2,328) olmuştur. Yerel LIME analizi, klasik modellerin yapısal ipucu içermeyen reklam SMS'lerinde yanılırken BERTurk'ün bağlamdan doğru karar verdiğini; BERTurk'ün tek hatasının ise günlük arkadaş sohbeti üslubunda yazılmış bir `0888` sohbet hattı mesajından kaynaklandığını ortaya koymuştur.

## Depo Yapısı

```text
turkce-spam-sms-xai/
├── Turkce_Spam_SMS_XAI.ipynb   # Uçtan uca deney, eğitim ve XAI defteri (Colab uyumlu)
├── requirements.txt            # Python bağımlılıkları
├── README.md                   # Proje dokümantasyonu
├── grafikler/                  # 300 DPI çözünürlüklü EDA, model ve SHAP/LIME grafikleri
└── sonuclar/                   # Model metrikleri ve hata analizi CSV çıktıları
```

## Tekrarlanabilirlik (Çalıştırma)

1. Veri setini (`TurkishSMSCollection.csv`) Kaggle veya GitHub bağlantısından indirip çalışma dizinine yerleştirin.
2. `Turkce_Spam_SMS_XAI.ipynb` defterini Google Colab üzerinde **T4 GPU** çalışma zamanı ile açın ve hücreleri sırayla çalıştırın (`SEED = 42`).

## Kaynakça

Karasoy, O., & Ballı, S. (2021). Spam SMS detection for Turkish language with deep text analysis and deep learning methods. *Arabian Journal for Science and Engineering*, 46, 1–19. https://doi.org/10.1007/s13369-021-06187-1