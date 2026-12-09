"""Лабораторная работа №6. Свёрточные сети - проверка сохранённой модели.

Загружает модель из файла model/cifar10_cnn.keras и проверяет точность классификатора.

Режимы:
  python predict.py --test                 точность на тестовой выборке CIFAR-10 (10 000 изображений)
  python predict.py --dir samples          точность на папке: подпапки = имена классов
  python predict.py --image photo.jpg      распознать один файл (любой размер, jpg/png)
  python predict.py --image a.png --show   то же, с окном и графиком вероятностей
"""
import argparse
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(HERE / ".keras"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import keras
from PIL import Image

MODEL = HERE / "model" / "cifar10_cnn.keras"
NAMES = json.loads((HERE / "model" / "class_names.json").read_text(encoding="utf-8"))
EN, RU = NAMES["en"], NAMES["ru"]
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def load_image(path):
    """Открывает файл, приводит к RGB и центрально обрезает до квадрата, затем 32x32."""
    img = Image.open(path).convert("RGB")
    w, h = img.size
    s = min(w, h)
    img = img.crop(((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2))
    return np.asarray(img.resize((32, 32), Image.BICUBIC), dtype=np.float32)


def eval_test(model, out_json=None):
    (_, _), (x_test, y_test) = keras.datasets.cifar10.load_data()
    y_test = y_test.ravel()
    loss, acc = model.evaluate(x_test, y_test, verbose=0)
    pred = model.predict(x_test, verbose=0).argmax(1)
    cm = np.zeros((10, 10), int)
    for t, p in zip(y_test, pred):
        cm[t, p] += 1
    print(f"Тестовая выборка: {len(y_test)} изображений, accuracy = {acc*100:.2f} %, loss = {loss:.4f}")
    per_class = {}
    for c in range(10):
        tp = cm[c, c]
        prec = tp / max(cm[:, c].sum(), 1)
        rec = tp / cm[c].sum()
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        per_class[EN[c]] = {"precision": prec, "recall": rec, "f1": f1}
        print(f"  {EN[c]:11s} ({RU[c]:10s}) recall={rec*100:5.1f} %  precision={prec*100:5.1f} %  F1={f1:.3f}")
    off = cm.copy()
    np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:6], off.shape))[0]
    confusions = [(EN[i], EN[j], int(off[i, j])) for i, j in top]
    print("Частые ошибки (истинный -> предсказанный):", confusions)
    if out_json:
        with open(out_json, "w", encoding="utf-8") as fh:
            json.dump({"accuracy": acc, "loss": loss, "correct": int((pred == y_test).sum()),
                       "per_class": per_class, "cm": cm.tolist(), "confusions": confusions,
                       "macro_f1": float(np.mean([v["f1"] for v in per_class.values()]))}, fh, indent=2)
    return cm


def eval_dir(model, root):
    root = Path(root)
    xs, ys, files = [], [], []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if d.name not in EN:
            print(f"Пропущена папка {d.name}: нет такого класса")
            continue
        for f in sorted(d.iterdir()):
            if f.suffix.lower() in IMG_EXT:
                xs.append(load_image(f)); ys.append(EN.index(d.name)); files.append(f)
    pred = model.predict(np.stack(xs), verbose=0).argmax(1)
    ys = np.array(ys)
    for f, t, p in zip(files, ys, pred):
        if t != p:
            print(f"  ошибка: {f.relative_to(root)} -> {EN[p]}")
    print(f"Папка {root}: {int((pred == ys).sum())} из {len(ys)} верно, accuracy = {(pred == ys).mean()*100:.2f} %")


def predict_image(model, path, show=False, save=None):
    x = load_image(path)
    prob = model.predict(x[None], verbose=0)[0]
    order = np.argsort(prob)[::-1]
    print(f"Файл: {path}")
    for i in order[:3]:
        print(f"  {EN[i]:11s} ({RU[i]}): {prob[i]*100:.2f} %")
    if show or save:
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), gridspec_kw={"width_ratios": [1, 1.6]})
        axes[0].imshow(Image.open(path).convert("RGB"))
        axes[0].set(title=f"{Path(path).name}\nпрогноз: {EN[order[0]]} ({prob[order[0]]*100:.1f} %)", xticks=[], yticks=[])
        axes[1].barh([f"{EN[i]} / {RU[i]}" for i in range(10)][::-1], prob[::-1] * 100, color="tab:blue")
        axes[1].set(xlabel="вероятность, %", xlim=(0, 100))
        axes[1].grid(alpha=0.3, axis="x")
        fig.tight_layout()
        if save:
            fig.savefig(save, dpi=150)
        if show:
            plt.show()
    return EN[order[0]], float(prob[order[0]])


def main():
    ap = argparse.ArgumentParser(description="Проверка CNN-классификатора CIFAR-10")
    ap.add_argument("--test", action="store_true", help="оценка на тестовой выборке CIFAR-10")
    ap.add_argument("--dir", help="папка с подпапками-классами")
    ap.add_argument("--image", help="путь к изображению")
    ap.add_argument("--show", action="store_true", help="показать окно с результатом")
    ap.add_argument("--save", help="сохранить картинку с результатом в файл")
    ap.add_argument("--json", help="сохранить метрики --test в json")
    args = ap.parse_args()

    model = keras.models.load_model(MODEL)
    print(f"Модель загружена: {MODEL.name}, параметров {model.count_params():,}")
    if args.test:
        eval_test(model, args.json)
    if args.dir:
        eval_dir(model, args.dir)
    if args.image:
        predict_image(model, args.image, args.show, args.save)
    if not (args.test or args.dir or args.image):
        while True:
            p = input("Путь к изображению (Enter - выход): ").strip().strip('"')
            if not p:
                break
            if Path(p).exists():
                predict_image(model, p, show=True)
            else:
                print("Файл не найден")


if __name__ == "__main__":
    main()
