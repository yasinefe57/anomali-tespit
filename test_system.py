"""Sistem doğrulama testleri (Quiz bölüm 9). Çıktı: outputs/test_results.txt"""
from pathlib import Path

from predict import AnomalyDetector

BASE = Path(__file__).resolve().parent
NORMAL = {"Temperature": 50, "Vibration": 0.8, "Pressure": 3.5,
          "Motor_RPM": 1400, "Current": 10, "Working_Hours": 12}

# (ad, kayıt, beklenen durum)
SCENARIOS = [
    ("1. Normal çalışma değerleri", NORMAL, "NORMAL"),
    ("2. Aşırı sıcaklık", {**NORMAL, "Temperature": 95}, "ANOMALI"),
    ("3. Yüksek titreşim", {**NORMAL, "Vibration": 4.5}, "ANOMALI"),
    ("4. Negatif motor devri", {**NORMAL, "Motor_RPM": -500}, "HATA"),
    ("5. Eksik sensör bilgisi", {k: v for k, v in NORMAL.items() if k != "Pressure"}, "HATA"),
    ("6. Sayısal alana metin", {**NORMAL, "Current": "yüksek"}, "HATA"),
    ("7. Tüm sensörler sıfır", {k: 0 for k in NORMAL}, "HATA"),
    ("8a. Makine M01 (bakım/arşiv kaydı 1)",
     {**NORMAL, "Machine_ID": "M01",
      "Maintenance_Note": "A-101: Motor titreşimi yükseldi.",
      "Archived_Task": "A-108: Haftalık personel yemek menüsü hazırlanacak."}, "NORMAL"),
    ("8b. Makine M02 (bakım/arşiv kaydı 2)",
     {**NORMAL, "Machine_ID": "M02",
      "Maintenance_Note": "A-103: Son bakım işlemi tamamlandı.",
      "Archived_Task": "A-102: NLP modeli oluşturulması gerekmektedir."}, "NORMAL"),
]


def main():
    detector = AnomalyDetector()
    results = detector.predict([record for _, record, _ in SCENARIOS])
    lines, passed = [], 0
    for (name, record, expected), result in zip(SCENARIOS, results):
        ok = result["status"] == expected
        passed += ok
        detail = result.get("message") or (
            f"hata={result['reconstruction_error']:.6f} eşik={result['threshold']:.6f}")
        lines.append(f"[{'GEÇTİ' if ok else 'KALDI'}] {name}\n"
                     f"    beklenen={expected} sonuç={result['status']} | {detail}")

    a, b = results[-2], results[-1]
    same = a["reconstruction_error"] == b["reconstruction_error"] and a["status"] == b["status"]
    lines.append("\nSenaryo 8 karşılaştırması: " + (
        "iki makinenin sonucu BİREBİR AYNI. Model yalnızca 6 sensör değerini kullanır; "
        "Machine_ID, bakım notu ve arşiv kaydı tahmini etkilemez." if same
        else "sonuçlar FARKLI (beklenmeyen durum)."))
    lines.append(f"\nToplam: {passed}/{len(SCENARIOS)} test geçti")

    text = "\n".join(lines) + "\n"
    print(text)
    (BASE / "outputs").mkdir(exist_ok=True)
    (BASE / "outputs" / "test_results.txt").write_text(text, encoding="utf-8")
    raise SystemExit(0 if passed == len(SCENARIOS) else 1)


if __name__ == "__main__":
    main()
