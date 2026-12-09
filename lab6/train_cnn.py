"""Лабораторная работа №6. Свёрточные сети - обучение.

Мельников Д. А., вариант 20. Набор данных CIFAR-10 (10 классов цветных
изображений 32x32). Скрипт загружает обучающую выборку средствами Keras,
строит и обучает свёрточную сеть и сохраняет модель в model/cifar10_cnn.keras.

Запуск:  python train_cnn.py [--epochs 30]
"""
import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(HERE / ".keras"))   # кэш датасета рядом с проектом
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import matplotlib.pyplot as plt
import keras
from keras import layers

CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]
CLASS_NAMES_RU = ["самолёт", "автомобиль", "птица", "кошка", "олень",
                  "собака", "лягушка", "лошадь", "корабль", "грузовик"]


def build_model():
    aug = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomRotation(0.05),
    ], name="augmentation")

    def block(x, filters):
        for _ in range(2):
            x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)
        return layers.Dropout(0.25)(x)

    inp = keras.Input((32, 32, 3))
    x = aug(inp)
    x = layers.Rescaling(1 / 255.0)(x)
    x = block(x, 32)    # 16x16
    x = block(x, 64)    # 8x8
    x = block(x, 128)   # 4x4
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inp, out, name="cifar10_cnn")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    keras.utils.set_random_seed(20)
    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    y_train, y_test = y_train.ravel(), y_test.ravel()
    # валидационная выборка - последние 5000 изображений обучающей части
    x_val, y_val = x_train[-5000:], y_train[-5000:]
    x_tr, y_tr = x_train[:-5000], y_train[:-5000]
    print(f"train={len(x_tr)}, val={len(x_val)}, test={len(x_test)}")

    model = build_model()
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    out = HERE / "model"
    out.mkdir(exist_ok=True)
    cb = [
        keras.callbacks.ModelCheckpoint(out / "cifar10_cnn.keras", monitor="val_accuracy", save_best_only=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True),
        keras.callbacks.CSVLogger(out / "history.csv"),
    ]
    hist = model.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=args.epochs,
                     batch_size=args.batch, callbacks=cb, verbose=2)

    model.save(out / "cifar10_cnn.keras")
    with open(out / "class_names.json", "w", encoding="utf-8") as fh:
        json.dump({"en": CLASS_NAMES, "ru": CLASS_NAMES_RU}, fh, ensure_ascii=False, indent=2)

    h = hist.history
    best = int(np.argmax(h["val_accuracy"]))
    info = {"epochs_run": len(h["loss"]), "best_epoch": best + 1,
            "best_val_accuracy": float(h["val_accuracy"][best]),
            "train_accuracy_at_best": float(h["accuracy"][best]),
            "params": int(model.count_params())}
    with open(out / "train_info.json", "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    print(info)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ep = np.arange(1, len(h["loss"]) + 1)
    axes[0].plot(ep, h["accuracy"], "o-", ms=3, label="train")
    axes[0].plot(ep, h["val_accuracy"], "s-", ms=3, label="validation")
    axes[0].set(title="Accuracy", xlabel="эпоха")
    axes[1].plot(ep, h["loss"], "o-", ms=3, label="train")
    axes[1].plot(ep, h["val_loss"], "s-", ms=3, label="validation")
    axes[1].set(title="Loss", xlabel="эпоха")
    for ax in axes:
        ax.axvline(best + 1, color="gray", ls=":", lw=1)
        ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "history.png", dpi=150)

    # Папка samples/ с примерами из тестовой выборки (по 3 на класс) для predict.py --dir
    samples = HERE / "samples"
    rng = np.random.default_rng(20)
    from PIL import Image
    for c, name in enumerate(CLASS_NAMES):
        d = samples / name
        d.mkdir(parents=True, exist_ok=True)
        for i in rng.choice(np.where(y_test == c)[0], 3, replace=False):
            Image.fromarray(x_test[i]).save(d / f"{i:05d}.png")


if __name__ == "__main__":
    main()
