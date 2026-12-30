"""Kaydedilmiş modelle tahmin (eğitim yapılmaz).

Örnek:
  python predict.py --temperature 50 --vibration 0.8 --pressure 3.5 --rpm 1400 --current 10 --hours 12
  python predict.py --file kayitlar.json
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import joblib
import numpy as np

BASE = Path(__file__).resolve().parent

# Fiziksel olarak geçerli giriş sınırları (normal çalışma aralığı DEĞİL).
# Arızalı ama mümkün olan değerler kabul edilir ve modele gönderilir.
LIMITS = {
    "Temperature": (-40, 300),
    "Vibration": (0, 100),
    "Pressure": (0, 100),
    "Motor_RPM": (0, 20000),
    "Current": (0, 500),
    "Working_Hours": (0, 24),
}


class InputError(ValueError):
    """Geçersiz sensör girişi."""


def validate(record):
    """Kaydı doğrular; yalnızca sensör alanlarını döndürür, diğer alanlar yok sayılır."""
    if not isinstance(record, dict):
        raise InputError("Her kayıt 'alan: değer' biçiminde olmalıdır.")
    values, problems = [], []
    for name, (low, high) in LIMITS.items():
        raw = record.get(name)
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            problems.append(f"Eksik sensör bilgisi: {name}")
            continue
        try:
            if isinstance(raw, bool):
                raise ValueError
            number = float(raw)
        except (TypeError, ValueError):
            problems.append(f"Sayısal olmayan değer: {name} = {raw!r}")
            continue
        if not math.isfinite(number):
            problems.append(f"Sonlu olmayan değer: {name} = {raw!r}")
        elif not low <= number <= high:
            problems.append(f"Fiziksel sınır dışı: {name} = {number:g} "
                            f"(geçerli aralık {low} - {high})")
        values.append(number)
    if problems:
        raise InputError("; ".join(problems))
    if all(v == 0 for v in values):
        raise InputError("Tüm sensör değerleri sıfır: makine kapalı veya sensör bağlantısı "
                         "kopuk olabilir. Tahmin yapılmadı.")
    return values


class AnomalyDetector:
    def __init__(self, base=BASE):
        from tensorflow import keras

        self.config = json.loads((base / "config.json").read_text(encoding="utf-8"))
        self.model = keras.models.load_model(base / self.config["model_file"])
        self.scaler = joblib.load(base / self.config["scaler_file"])
        self.threshold = self.config["threshold"]

    def score(self, rows):
        """Doğrulanmış satırlar için yeniden oluşturma hataları."""
        x = self.scaler.transform(np.array(rows, dtype=float)).astype("float32")
        pred = self.model.predict(x, verbose=0)
        return np.mean(np.square(x - pred), axis=1)

    def predict(self, records):
        results, rows, positions = [], [], []
        for i, record in enumerate(records):
            try:
                rows.append(validate(record))
                positions.append(i)
                results.append(None)
            except InputError as exc:
                results.append({"status": "HATA", "message": str(exc)})
        if rows:
            for i, error in zip(positions, self.score(rows)):
                flag = int(error > self.threshold)
                results[i] = {
                    "status": "ANOMALI" if flag else "NORMAL",
                    "is_anomaly": flag,
                    "reconstruction_error": float(error),
                    "threshold": self.threshold,
                }
        return results


def main():
    parser = argparse.ArgumentParser(description="Makine anomali tahmini")
    parser.add_argument("--file", help="JSON (kayıt veya kayıt listesi) ya da CSV dosyası")
    flags = {"temperature": "Temperature", "vibration": "Vibration", "pressure": "Pressure",
             "rpm": "Motor_RPM", "current": "Current", "hours": "Working_Hours"}
    for flag in flags:
        parser.add_argument(f"--{flag}")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    try:
        if args.file:
            path = Path(args.file)
            if path.suffix.lower() == ".csv":
                import pandas as pd
                records = pd.read_csv(path, encoding="utf-8-sig", dtype=str,
                                      keep_default_na=False).to_dict("records")
            else:
                records = json.loads(path.read_text(encoding="utf-8-sig"))
        else:
            records = {name: getattr(args, flag) for flag, name in flags.items()}
        if isinstance(records, dict):
            records = [records]
        if not isinstance(records, list):
            raise InputError("Dosya bir kayıt ya da kayıt listesi içermelidir.")
    except (OSError, ValueError) as exc:
        print(json.dumps([{"status": "HATA", "message": str(exc)}], ensure_ascii=False))
        sys.exit(2)

    results = AnomalyDetector().predict(records)
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if any(r["status"] == "HATA" for r in results):
        sys.exit(2)


if __name__ == "__main__":
    main()
