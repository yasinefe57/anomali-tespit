"""Ön işleme, üç Autoencoder deneyi, eşik belirleme, değerlendirme ve model kaydetme."""
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
EPOCHS = 20
BATCH_SIZE = 32
LEARNING_RATE = 0.001
HUBER_DELTA = 1.0
PERCENTILE = 95
FEATURES = ["Temperature", "Vibration", "Pressure", "Motor_RPM", "Current", "Working_Hours"]

BASE = Path(__file__).resolve().parent
PLOTS = BASE / "plots"
OUT = BASE / "outputs"


def build_model():
    """6 -> 64 -> 32 -> 16 -> 3 -> 16 -> 32 -> 64 -> 6"""
    inputs = keras.Input(shape=(len(FEATURES),), name="sensor_input")
    x = inputs
    for units, name in [(64, "enc_64"), (32, "enc_32"), (16, "enc_16")]:
        x = layers.Dense(units, activation="relu", name=name)(x)
    x = layers.Dense(3, activation="linear", name="bottleneck")(x)
    for units, name in [(16, "dec_16"), (32, "dec_32"), (64, "dec_64")]:
        x = layers.Dense(units, activation="relu", name=name)(x)
    outputs = layers.Dense(len(FEATURES), activation="linear", name="reconstruction")(x)
    return keras.Model(inputs, outputs, name="autoencoder")


def sample_errors(model, x):
    """Ortak yeniden oluşturma hatası: her kayıt için 6 özellik üzerinden ortalama kare hata."""
    pred = model.predict(x, verbose=0)
    return np.mean(np.square(x - pred), axis=1)


def main():
    PLOTS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    tf.config.experimental.enable_op_determinism()

    # ---------------- 4. Veri ön işleme ----------------
    df = pd.read_csv(BASE / "factory_dataset.csv", encoding="utf-8-sig")
    normal = df[df["Is_Anomaly"] == 0]
    anomaly = df[df["Is_Anomaly"] == 1]
    train_df, rest = train_test_split(normal, train_size=0.70, random_state=SEED)
    val_df, test_normal = train_test_split(rest, train_size=1 / 3, random_state=SEED)
    test_df = pd.concat([test_normal, anomaly]).sample(frac=1, random_state=SEED)

    scaler = StandardScaler().fit(train_df[FEATURES].to_numpy())  # yalnızca eğitim verisi
    x_train = scaler.transform(train_df[FEATURES].to_numpy()).astype("float32")
    x_val = scaler.transform(val_df[FEATURES].to_numpy()).astype("float32")
    x_test = scaler.transform(test_df[FEATURES].to_numpy()).astype("float32")
    y_test = test_df["Is_Anomaly"].to_numpy()

    report = [
        f"Toplam kayıt: {len(df)} | normal: {len(normal)} | anomali: {len(anomaly)}",
        f"Model sütunları: {FEATURES}",
        f"Model dışı sütunlar: {[c for c in df.columns if c not in FEATURES]}",
        f"Eğitim (normal %70): {len(train_df)}",
        f"Doğrulama (normal %10): {len(val_df)}",
        f"Test: {len(test_df)} = {len(test_normal)} normal (%20) + {len(anomaly)} anomali",
        f"Eğitim girdisi X boyutu: {x_train.shape} | hedef Y boyutu: {x_train.shape} (Y = X)",
        f"Doğrulama girdisi boyutu: {x_val.shape} | hedef boyutu: {x_val.shape}",
        f"Test girdisi boyutu: {x_test.shape} | test etiket boyutu: {y_test.shape}",
        f"Bir batch: girdi ({BATCH_SIZE}, {len(FEATURES)}), hedef ({BATCH_SIZE}, {len(FEATURES)})",
    ]
    print("\n".join(report))
    (OUT / "preprocessing.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

    # ---------------- 5. Mimari ve parametre sayısı ----------------
    keras.utils.set_random_seed(SEED)
    base_model = build_model()
    initial_weights = base_model.get_weights()

    sizes = [6, 64, 32, 16, 3, 16, 32, 64, 6]
    calc = [f"{a} x {b} + {b} = {a * b + b}" for a, b in zip(sizes, sizes[1:])]
    total = sum(a * b + b for a, b in zip(sizes, sizes[1:]))
    lines = []
    base_model.summary(print_fn=lambda s, **kw: lines.append(s))
    assert total == base_model.count_params(), "Elle hesap model.summary ile uyuşmuyor"
    summary = "\n".join(lines) + "\n\nElle hesap (girdi x nöron + bias):\n" + "\n".join(calc) \
        + f"\nToplam = {total} | model.count_params() = {base_model.count_params()}\n"
    print(summary)
    (OUT / "model_summary.txt").write_text(summary, encoding="utf-8")

    # ---------------- 6. Kayıp fonksiyonu deneyleri ----------------
    experiments = {
        "Model A (MSE)": "mse",
        "Model B (MAE)": "mae",
        "Model C (Huber)": keras.losses.Huber(delta=HUBER_DELTA),
    }
    models, histories, results, thresholds, test_errors = {}, {}, [], {}, {}
    val_common = {}
    steps = math.ceil(len(x_train) / BATCH_SIZE)

    for name, loss in experiments.items():
        keras.utils.set_random_seed(SEED)  # aynı karıştırma sırası
        model = build_model()
        model.set_weights(initial_weights)  # aynı başlangıç ağırlıkları
        assert all(np.array_equal(a, b) for a, b in zip(model.get_weights(), initial_weights))
        model.compile(optimizer=keras.optimizers.Adam(LEARNING_RATE), loss=loss)

        start = time.perf_counter()
        history = model.fit(x_train, x_train, validation_data=(x_val, x_val),
                            epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)
        duration = time.perf_counter() - start

        # ---------------- 7. Anomali tespiti ----------------
        val_err = sample_errors(model, x_val)
        threshold = float(np.percentile(val_err, PERCENTILE))  # yalnızca doğrulama verisi
        err = sample_errors(model, x_test)
        y_pred = (err > threshold).astype(int)

        # ---------------- 8. Performans ----------------
        recon = model.predict(x_test, verbose=0)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred),
            "F1_Score": f1_score(y_test, y_pred),
            "Test_MSE": float(np.mean(np.square(x_test - recon))),
            "Test_MAE": float(np.mean(np.abs(x_test - recon))),
            "Val_MSE_Common": float(val_err.mean()),
            "Val_MAE": float(np.mean(np.abs(x_val - model.predict(x_val, verbose=0)))),
            "Final_Train_Loss": history.history["loss"][-1],
            "Final_Val_Loss": history.history["val_loss"][-1],
            "Train_Time_s": duration,
            "Threshold": threshold,
            "Iterations": steps * EPOCHS,
            "TN": tn, "FP": fp, "FN": fn, "TP": tp,
        })
        models[name], histories[name] = model, history.history
        thresholds[name], test_errors[name] = threshold, err
        val_common[name] = float(val_err.mean())

    res = pd.DataFrame(results)
    res.to_csv(BASE / "results.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    print(res.T.to_string(header=False))
    print(f"\nHuber delta = {HUBER_DELTA}")
    print(f"İterasyon: {steps} adım x {EPOCHS} epoch = {steps * EPOCHS} (model başına), "
          f"toplam {3 * steps * EPOCHS}")

    pd.DataFrame([
        {"Model": n, "Epoch": i + 1, "Train_Loss": h["loss"][i], "Val_Loss": h["val_loss"][i]}
        for n, h in histories.items() for i in range(EPOCHS)
    ]).to_csv(OUT / "training_history.csv", index=False, float_format="%.6f")

    # Arıza türüne göre yakalama oranı ve eşik duyarlılığı (yalnızca raporlama amaçlı)
    types = test_df["Failure_Type"].to_numpy()
    by_type = pd.DataFrame({
        n: {t: float((test_errors[n][types == t] > thresholds[n]).mean())
            for t in sorted(set(types))} for n in models
    })
    by_type.to_csv(OUT / "detection_by_failure_type.csv", encoding="utf-8-sig")
    print("\nAlarm oranı (arıza türüne göre; 'Normal' satırı yanlış alarm oranıdır):")
    print(by_type.round(3).to_string())

    # ---------------- 10. En iyi model: doğrulama ortak hatası ----------------
    best = min(val_common, key=val_common.get)
    best_model, best_thr = models[best], thresholds[best]
    print(f"\nSeçilen model (doğrulama ortak MSE en düşük): {best}")

    sensitivity = []
    val_err = sample_errors(best_model, x_val)
    for p in [90, 95, 97.5, 99, 100]:
        thr = float(np.percentile(val_err, p))
        pred = (test_errors[best] > thr).astype(int)
        sensitivity.append({
            "Percentile": p, "Threshold": thr,
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred), "F1_Score": f1_score(y_test, pred),
            "False_Alarms": int(((pred == 1) & (y_test == 0)).sum()),
            "Missed": int(((pred == 0) & (y_test == 1)).sum()),
        })
    sens = pd.DataFrame(sensitivity)
    sens.to_csv(OUT / "threshold_sensitivity.csv", index=False, float_format="%.6f")
    print(sens.to_string(index=False))

    make_plots(res, histories, test_errors, thresholds, y_test)

    pred_before = best_model.predict(x_test, verbose=0)
    best_model.save(BASE / "anomaly_model.keras")
    joblib.dump(scaler, BASE / "scaler.pkl")
    config = {
        "model_name": best,
        "model_file": "anomaly_model.keras",
        "scaler_file": "scaler.pkl",
        "features": FEATURES,
        "threshold": best_thr,
        "threshold_percentile": PERCENTILE,
        "error_metric": "mean_squared_error_per_sample_on_scaled_features",
        "huber_delta": HUBER_DELTA,
    }
    (BASE / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False),
                                      encoding="utf-8")

    verify_reload(pred_before, x_test, test_df, test_errors[best], best_thr)


def verify_reload(pred_before, x_test, test_df, err_before, threshold):
    """Kaydetme öncesi / yeniden yükleme sonrası ve predict.py çıktılarının eşleşmesi."""
    reloaded = keras.models.load_model(BASE / "anomaly_model.keras")
    pred_after = reloaded.predict(x_test, verbose=0)
    max_diff = float(np.max(np.abs(pred_before - pred_after)))
    assert np.allclose(pred_before, pred_after, atol=1e-6), "Yeniden yükleme sonrası fark var"

    # predict.py ayrı bir süreçte, eğitim yapmadan çalıştırılır.
    sample = test_df.head(20)
    sample_file = OUT / "verify_sample.json"
    sample_file.write_text(json.dumps(sample[FEATURES].to_dict("records")), encoding="utf-8")
    proc = subprocess.run([sys.executable, str(BASE / "predict.py"), "--file", str(sample_file)],
                          capture_output=True, text=True, encoding="utf-8", check=True)
    outputs = json.loads(proc.stdout)
    errs = np.array([o["reconstruction_error"] for o in outputs])
    flags = [o["is_anomaly"] for o in outputs]
    assert np.allclose(errs, err_before[:20], rtol=1e-4, atol=1e-6), "predict.py hataları farklı"
    assert flags == [int(e > threshold) for e in err_before[:20]], "predict.py kararları farklı"
    sample_file.unlink()

    text = (f"Yeniden yükleme doğrulaması: {len(x_test)} test kaydında en büyük fark = "
            f"{max_diff:.2e} -> EŞLEŞTİ\n"
            f"predict.py (ayrı süreç, eğitimsiz): 20/20 kayıtta hata ve karar EŞLEŞTİ\n")
    (OUT / "reload_verification.txt").write_text(text, encoding="utf-8")
    print("\n" + text)


def make_plots(res, histories, test_errors, thresholds, y_test):
    names = list(histories)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, n in zip(axes, names):
        ax.plot(range(1, EPOCHS + 1), histories[n]["loss"], label="Eğitim")
        ax.plot(range(1, EPOCHS + 1), histories[n]["val_loss"], label="Doğrulama")
        ax.set(title=n, xlabel="Epoch", ylabel="Kayıp")
        ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "loss_curves.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, n in zip(axes, names):
        err = test_errors[n]
        bins = np.logspace(np.log10(err.min()), np.log10(err.max()), 45)
        ax.hist(err[y_test == 0], bins=bins, alpha=0.6, label="Normal")
        ax.hist(err[y_test == 1], bins=bins, alpha=0.6, label="Anomali")
        ax.axvline(thresholds[n], color="red", linestyle="--", label=f"Eşik {thresholds[n]:.3f}")
        ax.set(title=n, xlabel="Yeniden oluşturma hatası (log)", ylabel="Kayıt", xscale="log")
        ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / "error_distributions.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, (_, row) in zip(axes, res.iterrows()):
        cm = np.array([[row.TN, row.FP], [row.FN, row.TP]], dtype=int)
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Normal", "Anomali"])
        ax.set_yticks([0, 1], ["Normal", "Anomali"])
        ax.set(title=row.Model, xlabel="Tahmin", ylabel="Gerçek")
    fig.tight_layout()
    fig.savefig(PLOTS / "confusion_matrices.png", dpi=130)
    plt.close(fig)

    ax = res.set_index("Model")[["Accuracy", "Precision", "Recall", "F1_Score"]].plot.bar(
        figsize=(9, 4.5), rot=0, ylim=(0, 1.15))
    ax.legend(ncol=4, loc="upper center")
    ax.set_xlabel("")
    ax.figure.tight_layout()
    ax.figure.savefig(PLOTS / "metric_comparison.png", dpi=130)
    plt.close(ax.figure)


if __name__ == "__main__":
    main()
