# Yapay Zekâ Kullanım Kaydı

**Araç:** Claude Code (Anthropic). Quizde yapay zekâ kullanımı serbesttir.

**Yapılan iş:** Quiz PDF'i araca verildi. Veri üretimi, eğitim, tahmin ve test kodları ile README ve bu kayıt yapay zekâ tarafından hazırlandı; kodlar öğrencinin bilgisayarında çalıştırıldı.

## Karşılaşılan sorunlar ve çözümleri

| Sorun | Çözüm |
|---|---|
| Bilgisayarda yalnızca Python 3.15 vardı; TensorFlow ortamı bununla kurulmadı. | Python 3.12.10 kuruldu, ayrı sanal ortam oluşturuldu. |
| TensorFlow 2.22.1, NumPy 2.6.0 ile içe aktarılırken `AttributeError: ... '_tf_api_names'` hatası verdi. | NumPy `<2.3` sürümüne (2.2.6) indirildi; `requirements.txt` içinde sabitlendi. |

## Tasarım kararları

- Normal veride sensörler ortak bir yük değişkenine bağlandı. Tamamen bağımsız rastgele değerlerde 3 nöronlu bottleneck'in öğrenebileceği bir ilişki olmazdı.
- Metin alanları etiketten bağımsız rastgele atandı (etiket sızıntısını önlemek için).
- Arşiv kayıtlarındaki ilgisiz istekler (NLP, satış tahmini, yemek menüsü, Softmax ayarı vb.) uygulanmadı.
- Bottleneck ve çıkış katmanı lineer, diğer gizli katmanlar ReLU seçildi.
- Model, test sonucuna göre değil doğrulama ortak hatasına göre seçildi.

## Doğrulama yöntemleri

- Elle hesaplanan parametre sayısı (6.217) `model.count_params()` ile `assert` edildi.
- Üç modelin başlangıç ağırlıklarının eşitliği `assert` ile kontrol edildi.
- Ölçekleyici yalnızca eğitim verisine `fit` edildi; eşik yalnızca doğrulama hatalarından hesaplandı.
- Kaydetme öncesi ve yeniden yükleme sonrası 450 test tahmini karşılaştırıldı (en büyük fark 0).
- `predict.py` ayrı süreçte çalıştırılıp 20 kaydın hata ve kararları karşılaştırıldı.
- `test_system.py` ile quizdeki senaryolar test edildi (9/9 geçti).

## Sınırlamalar

- Veri sentetiktir ve sonuçlar tek seed ile alınmıştır.
- Basınç arızalarının bir kısmı kaçmaktadır.
