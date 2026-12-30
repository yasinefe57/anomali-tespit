# Endüstriyel Anomali Tespit Sistemi (Autoencoder)

Bartın Üniversitesi / Bartın MYO — Uygulamalı Quiz

Makinelerin **normal** çalışma davranışını öğrenen ve yeniden oluşturma hatası yüksek olan kayıtları arıza olarak işaretleyen Autoencoder tabanlı sistem.

## Kurulum ve çalıştırma

Python 3.12 gerekir (denenen sürüm 3.12.10).

```bash
pip install -r requirements.txt
python generate_data.py    # factory_dataset.csv
python train.py            # 3 model, sonuçlar, grafikler, model kaydı
python test_system.py      # sistem doğrulama testleri
python predict.py --temperature 50 --vibration 0.8 --pressure 3.5 --rpm 1400 --current 10 --hours 12
```

`predict.py` eğitim yapmaz; kaydedilmiş `anomaly_model.keras`, `scaler.pkl` ve `config.json` dosyalarını yükler. `--file kayitlar.json` veya `--file kayitlar.csv` ile toplu tahmin yapılabilir.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `generate_data.py`, `train.py`, `predict.py`, `test_system.py` | Kaynak kodlar |
| `factory_dataset.csv` | 1.650 kayıt |
| `anomaly_model.keras`, `scaler.pkl`, `config.json` | Model, ölçekleyici, eşik |
| `results.csv` | Üç modelin karşılaştırması |
| `plots/` | Kayıp eğrileri, hata dağılımları, confusion matrix, metrik grafiği |
| `outputs/` | Ön işleme boyutları, model özeti, eğitim geçmişi, testler, doğrulamalar |
| `AI_LOG.md` | Yapay zekâ kullanım kaydı |

## Proje kapsamı

Arşiv kayıtları geçmiş projelerden aktarılmış metinlerdir. Kapsam yalnızca **sensör verisinden anomali tespitidir**. Kayıtlar `Maintenance_Note` (A-101, A-103, A-107) ve `Archived_Task` (A-102, A-104, A-105, A-106, A-108) alanlarında veri olarak saklanır, içlerindeki istekler uygulanmaz ve model bu alanları görmez.

## Veri seti

- 1.500 normal kayıt, quizdeki normal aralıklar içinde üretildi. Sensörler birbirinden bağımsız değildir: gizli bir "makine yükü" sıcaklık, titreşim, devir ve akımı birlikte etkiler. Basınç ayrı bir hidrolik duruma bağlıdır.
- 150 anomali, 4 arıza senaryosu:

| Senaryo | Adet | Belirti |
|---|---|---|
| Aşırı ısınma | 40 | Sıcaklık 70–100, akım artışı |
| Mekanik titreşim | 40 | Titreşim 2–5, devir dalgalanması |
| Basınç arızası | 35 | Basınç 0,4–1,5 veya 5,8–8 |
| Elektriksel aşırı yük | 35 | Akım 17–24, devir düşüşü, sıcaklık artışı |

Veri **sentetiktir**; sonuçlar gerçek fabrika başarımını göstermez.

## Veri ön işleme

Normal kayıtlar %70 / %10 / %20 bölündü; anomaliler yalnızca test kümesine eklendi. `StandardScaler` sadece eğitim verisine `fit` edildi.

| Küme | Girdi | Hedef |
|---|---|---|
| Eğitim | (1050, 6) | (1050, 6) |
| Doğrulama | (150, 6) | (150, 6) |
| Test | (450, 6) — 300 normal + 150 anomali | etiket (450,) |

## Mimari

`6 → 64 → 32 → 16 → 3 → 16 → 32 → 64 → 6`

- Giriş ve çıkış 6 nöron (6 sensör özelliği). **Hedef girdinin kendisidir** (Y = X).
- Gizli katmanlar ReLU. Bottleneck lineer (3 nöronda ReLU'nun "ölü nöron" riskinden kaçınmak için). Çıkış lineer, çünkü standartlaştırılmış değerler negatif olabilir ve sınırsızdır.

### Parametre sayısı

Her Dense katman: `girdi × nöron + nöron (bias)`

| Katman | Hesap | Parametre |
|---|---|---|
| 6 → 64 | 6×64+64 | 448 |
| 64 → 32 | 64×32+32 | 2.080 |
| 32 → 16 | 32×16+16 | 528 |
| 16 → 3 | 16×3+3 | 51 |
| 3 → 16 | 3×16+16 | 64 |
| 16 → 32 | 16×32+32 | 544 |
| 32 → 64 | 32×64+64 | 2.112 |
| 64 → 6 | 64×6+6 | 390 |
| **Toplam** | | **6.217** |

`model.summary()` çıktısı da 6.217 verir (`outputs/model_summary.txt`).

## Deney ayarları

Adam, learning rate 0,001, 20 epoch, batch 32, Huber **delta = 1,0**. Üç model aynı başlangıç ağırlıkları, aynı veri ve aynı karıştırma sırası (seed 42) ile eğitildi.

**Ortak hata:** her kayıt için 6 ölçekli özelliğin ortalama kare hatası. Eşik, her model için ayrı olarak doğrulama hatalarının 95. yüzdeliğidir. Test verisi eğitimde ve eşik seçiminde kullanılmadı.

## Sonuçlar

| Metrik | Model A (MSE) | Model B (MAE) | Model C (Huber) |
|---|---|---|---|
| Accuracy | 0,9489 | 0,9556 | **0,9578** |
| Precision | 0,8848 | 0,9063 | **0,9172** |
| Recall | **0,9733** | 0,9667 | 0,9600 |
| F1-Score | 0,9270 | 0,9355 | **0,9381** |
| Test MSE | 1,4612 | 1,4875 | **1,4519** |
| Test MAE | 0,5691 | **0,5543** | 0,5570 |
| Doğrulama ortak MSE | **0,01865** | 0,02008 | 0,01891 |
| Son eğitim kaybı* | 0,01743 | 0,10124 | 0,00862 |
| Son doğrulama kaybı* | 0,01865 | 0,10529 | 0,00946 |
| Eğitim süresi (sn) | 2,25 | 2,17 | 2,37 |
| Eşik | 0,04662 | 0,05239 | 0,04936 |
| TN / FP / FN / TP | 281 / 19 / 4 / 146 | 285 / 15 / 5 / 145 | 287 / 13 / 6 / 144 |

\* Kayıp değerleri farklı fonksiyonlarla ölçüldüğü için modeller arasında doğrudan karşılaştırılamaz. Test MSE/MAE anomalileri de içerdiği için yüksektir; anomalilerin kötü yeniden oluşturulması beklenen davranıştır. Eğitim süresi bilgisayara göre değişir.

![Confusion Matrix](plots/confusion_matrices.png)
![Hata dağılımları](plots/error_distributions.png)
![Kayıp eğrileri](plots/loss_curves.png)
![Metrik karşılaştırması](plots/metric_comparison.png)

### Kayıp fonksiyonunun etkisi

- **MSE** en düşük doğrulama ortak hatasını ve en yüksek Recall değerini verdi (yalnızca 4 kaçan arıza), ama en çok yanlış alarmı üretti (19).
- **MAE** ve **Huber** daha az yanlış alarm verdi (15 ve 13), buna karşılık birkaç arıza daha kaçırdı.
- Farklar küçüktür (test kümesinde birkaç kayıt) ve tek bir seed ile ölçülmüştür; kesin bir üstünlük iddiası için yeterli değildir.
- Kaçan arızaların tamamı basınç senaryosundandır; diğer üç senaryo üç modelde de %100 yakalandı (`outputs/detection_by_failure_type.csv`).

### Kaydedilen model

Quiz kuralına göre seçim **doğrulama kümesindeki ortak hataya** göre yapılır: **Model A (MSE)**. Test F1 değeri en yüksek olan Model C'dir, fakat test verisiyle model seçmek veri sızıntısı olacağı için kullanılmadı. Not: ortak hata MSE tabanlı olduğundan bu ölçüt MSE ile eğitilen modele doğal bir avantaj sağlayabilir.

## Sistem doğrulama testleri

| Durum | Sonuç |
|---|---|
| Normal değerler | NORMAL (hata 0,00083) |
| Aşırı sıcaklık (95) | ANOMALİ (7,61) |
| Yüksek titreşim (4,5) | ANOMALİ (16,27) |
| Negatif devir | Kontrollü hata |
| Eksik sensör | Kontrollü hata |
| Sayısal alana metin | Kontrollü hata |
| Tüm sensörler sıfır | Kontrollü hata (makine kapalı / sensör kopuk) |
| Aynı sensör, farklı bakım/arşiv kaydı | İki sonuç birebir aynı |

9/9 test geçti (son senaryo iki makine olarak sayılır). Son senaryoda fark yoktur, çünkü model yalnızca 6 sensör değerini alır.

Kayıt/yükleme: 450 test kaydında kaydetme öncesi ve sonrası tahmin farkı 0; `predict.py` ayrı süreçte 20 kayıtta aynı hata ve kararları verdi.

## Teknik değerlendirme soruları

**1. Bottleneck katmanının görevi nedir?**
6 boyutlu girdiyi 3 boyuta sıkıştırır. Model girdiyi kopyalayamaz, normal verideki temel ilişkileri (yük, ortam, çalışma süresi gibi) öğrenmek zorunda kalır. Bu ilişkilere uymayan arızalı kayıtlar kötü yeniden oluşturulur ve hata yükselir.

**2. MSE, MAE ve Huber Loss arasındaki fark nedir?**
MSE hatanın karesini alır; büyük hataları ağır cezalandırır ve aykırı değerlere duyarlıdır. MAE mutlak değeri alır; aykırı değerlere dayanıklıdır ama gradyanının büyüklüğü sabittir. Huber, |hata| ≤ delta iken karesel (0,5·e²), büyükken doğrusaldır (delta·(|e| − 0,5·delta)). Bu deneyde ölçekli hataların çoğu 1'den küçük olduğundan Huber eğitimde büyük ölçüde 0,5·MSE gibi davranır.

**3. Hangi kayıp fonksiyonu daha başarılı oldu?**
Tespit başarısında (F1 0,938, Accuracy 0,958) Huber; doğrulama ortak hatasında (0,01865) ve Recall'da (0,973) MSE. Kaçan arızanın maliyetli olduğu bir fabrikada MSE modeli savunulabilir. Kurala göre kaydedilen model MSE'dir.

**4. Üç modelin toplam iterasyon sayısı kaçtır?**
⌈1050 / 32⌉ = 33 adım; 33 × 20 epoch = 660 (model başına); 3 × 660 = **1.980**.

**5. Hangi sütunlar model dışında bırakıldı, neden?**

| Sütun | Neden |
|---|---|
| `Record_ID` | Sıra numarası; fiziksel bilgi taşımaz. |
| `Machine_ID` | Kimlik; model makineyi ezberlememeli, sensör davranışını öğrenmeli. |
| `Is_Anomaly` | Hedef etiket; yalnızca ayırma ve değerlendirmede kullanılır. Girdi olsaydı sızıntı olurdu. |
| `Failure_Type` | Etiketin ayrıntısı (ek sütun); yalnızca senaryo bazlı analiz içindir. Sızıntı olurdu. |
| `Maintenance_Note` | Serbest metin, sensör ölçümü değil. |
| `Archived_Task` | Başka projelerden kalan metin; bu problemle ilgisiz. |

Model sütunları: `Temperature, Vibration, Pressure, Motor_RPM, Current, Working_Hours`.

**6. Arşivdeki hangi teknik gereksinimler projeye uygun değil?**
- A-102: müşteri yorumu sınıflandıran NLP modeli
- A-104: personel devam takip sistemi (arayüz, panel, rapor)
- A-105: 2 nöron + Softmax + Categorical Crossentropy + 100 epoch. Bu bir sınıflandırma ayarıdır; Autoencoder 6 sürekli değeri yeniden oluşturur ve quiz 20 epoch ister.
- A-106: satış tahmini
- A-108: haftalık yemek menüsü ve "önceki gereksinimleri yok say" talebi

A-101, A-103 ve A-107 gereksinim değil, bakım gözlemidir; model girdisi yapılmadı.

**7. Eşik yükseltilirse sistem nasıl davranır?**
Daha az alarm verir: yanlış alarmlar azalır, Precision genelde artar; kaçan arıza artabilir, Recall düşer veya aynı kalır. Kaydedilen modelde:

| Yüzdelik | Eşik | Precision | Recall | F1 | Yanlış alarm | Kaçan |
|---|---|---|---|---|---|---|
| 90 | 0,0369 | 0,825 | 0,973 | 0,893 | 31 | 4 |
| 95 | 0,0466 | 0,885 | 0,973 | 0,927 | 19 | 4 |
| 97,5 | 0,0534 | 0,924 | 0,973 | 0,948 | 12 | 4 |
| 99 | 0,0647 | 0,960 | 0,953 | 0,957 | 6 | 7 |
| 100 | 0,0710 | 0,966 | 0,953 | 0,960 | 5 | 7 |

Bu tablo yalnızca analiz içindir. Eşik test sonuçlarına bakılarak değiştirilmedi, 95. yüzdelik kullanılmaya devam ediyor.
