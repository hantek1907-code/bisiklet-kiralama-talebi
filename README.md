# Saatlik Bisiklet Kiralama Talebi — Rassal Orman Regresyonu

Bu proje, hava ve takvim koşullarını kullanarak saatlik bisiklet kiralama sayısını (`cnt`) tahmin eder. Rassal Orman Regresyonu ile UCI Bike Sharing veri seti kullanılmıştır.

Site : https://bisiklet-kiralama-talebi-appkwqrneqh5ttirzcuzvmd.streamlit.app/

## Veri seti

- **Kaynak:** [UCI Machine Learning Repository — Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
- **Kullanılan dosya:** Saatlik kayıtları içeren `hour.csv`
- **Hedef:** `cnt` (saatteki toplam kiralama sayısı)
- **Özellikler:** Mevsim, yıl, ay, saat, tatil/iş günü, hava durumu ve normalize edilmiş hava ölçümleri
- **Hedef sızıntısını önleme:** `casual` ve `registered`, `cnt` değerini doğrudan oluşturduğu için modele alınmaz. `instant` ve tarih sütunu da özellik olarak kullanılmaz.
- Veri klasöründe `hour.csv` yoksa program veri setini UCI'den indirip `data/hour.csv` konumuna kaydeder. İsterseniz veri dosyasını bu konuma önceden koyabilirsiniz.

## Kurulum ve çalıştırma

Python 3.10 veya üzeri önerilir.

```bash
python -m pip install -r requirements.txt
python rassal_orman_bisiklet_talebi.py
```

İlk çalıştırmada internet bağlantısı gerekir (CSV dosyasını önceden `data/hour.csv` konumuna koymadıysanız). Programın ürettiği çizimler ve metrikler `outputs/` klasörüne kaydedilir.

## Streamlit web uygulaması

Etkileşimli web arayüzünü başlatmak için:

```bash
streamlit run app.py
```

Uygulama model metriklerini, veri keşif grafiklerini ve seçilen hava/takvim koşulları için saatlik bisiklet talebi tahminini gösterir. İlk açılışta eğitim ve test değerlendirmesi yapılır; sonuçlar oturum boyunca önbelleğe alınır.

## Yöntem ve veri ön işleme

1. Veri boyutu, veri tipleri, istatistiksel özetler ve eksik değerler incelenir; tekrar satırlar ve hedefi eksik kayıtlar temizlenir.
2. Kategorik takvim/hava değişkenleri en sık değer ile doldurulup One-Hot Encoding ile kodlanır. Sayısal değişkenler medyan ile doldurulup StandardScaler ile ölçeklenir.
3. Rassal Orman ağaç tabanlı olduğu için ölçeklendirmeye duyarlı değildir; StandardScaler, istenen ön işleme adımlarını tamamlamak için aynı Pipeline içinde uygulanır.
4. Kayıtlar kronolojik sıralanır; ilk %80 eğitim, en yeni %20 test için ayrılır. Ön işleme adımları yalnızca eğitim verisi üzerinde `Pipeline` aracılığıyla öğrenilir.
5. Model performansı R², MAE ve RMSE ile test kümesinde ölçülür.

## EDA ve çıktılar

Program en az üç anlamlı grafiği ve gerçek-tahmin karşılaştırmasını üretir:

- `outputs/hedef_dagilimi.png`: hedef değişkenin dağılımı
- `outputs/korelasyon_isiharitasi.png`: sayısal değişkenlerin korelasyon ısı haritası
- `outputs/saatlik_ortalama.png`: günün saatlerine göre ortalama kiralama
- `outputs/gercek_tahmin.png`: test kümesinde gerçek ve tahmin edilen değerler
- `outputs/metrikler.csv`: test metrikleri

MAE, tahminlerin gerçek kiralama sayısından ortalama kaç bisiklet saptığını; RMSE büyük hataları daha fazla cezalandıran ortalama hata büyüklüğünü gösterir. R², hedef değişkendeki değişimin ne kadarının model tarafından açıklandığını belirtir; 1'e yaklaştıkça daha iyidir. Sonuçlar program çalıştırıldığında hesaplanır; farklı kütüphane sürümleri ve çalıştırma ortamlarında küçük değişiklikler olabilir.

## Depo düzeni

```text
.
├── data/                         # İlk çalıştırmada indirilen hour.csv
├── outputs/                      # Üretilen grafik ve metrikler
├── app.py                        # Streamlit web arayüzü
├── rassal_orman_bisiklet_talebi.py
├── requirements.txt
└── README.md
```

## Kaynak

Fanaee-T, H. & Gama, J. (2013). *Event labeling combining ensemble detectors and background knowledge*. Progress in Artificial Intelligence. Veri seti UCI Machine Learning Repository üzerinden dağıtılır.
