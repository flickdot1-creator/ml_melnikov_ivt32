"""Лабораторная работа №4. Основы нейронных сетей.

Мельников Д. А., вариант 20: Pen-Based Recognition of Handwritten Digits (UCI).

1. Набор уже разделён авторами на pendigits.tra (обучение) и pendigits.tes (тест);
   из обучающей части дополнительно выделяется валидационная выборка (20 %).
2. Масштабирование признаков StandardScaler (параметры только по train).
3. Perceptron и MLPClassifier, подбор параметров по validation.
4. Итоговая точность на тестовой выборке.
5. Эксперименты: скорость обучения, коэффициент регуляризации,
   функция оптимизации (solver), число нейронов скрытого слоя.
"""
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
SEED = 42

# ---------- 1. Данные ----------
cols = [f"f{i}" for i in range(16)] + ["digit"]
train_full = pd.read_csv(HERE / "data" / "pendigits.tra", header=None, names=cols, skipinitialspace=True)
test = pd.read_csv(HERE / "data" / "pendigits.tes", header=None, names=cols, skipinitialspace=True)
X_full, y_full = train_full.drop(columns="digit").to_numpy(float), train_full["digit"].to_numpy()
X_test, y_test = test.drop(columns="digit").to_numpy(float), test["digit"].to_numpy()

X_train, X_val, y_train, y_val = train_test_split(
    X_full, y_full, test_size=0.2, stratify=y_full, random_state=SEED)
print(f"train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")
class_dist = pd.DataFrame({
    "train_full": pd.Series(y_full).value_counts().sort_index(),
    "test": pd.Series(y_test).value_counts().sort_index(),
})
print(class_dist)

# ---------- 2. Масштабирование ----------
scaler = StandardScaler().fit(X_train)
Xtr, Xva, Xte = scaler.transform(X_train), scaler.transform(X_val), scaler.transform(X_test)


def evaluate(model, X, y):
    p = model.predict(X)
    return accuracy_score(y, p), f1_score(y, p, average="macro")


def fit_eval(model):
    t = time.perf_counter()
    model.fit(Xtr, y_train)
    dt = time.perf_counter() - t
    tr_acc, _ = evaluate(model, Xtr, y_train)
    va_acc, va_f1 = evaluate(model, Xva, y_val)
    return {"train_acc": tr_acc, "val_acc": va_acc, "val_f1": va_f1, "time": dt}


res = {"sizes": {"train": len(X_train), "val": len(X_val), "test": len(X_test)},
       "class_dist": class_dist.to_dict()}

# Влияние масштабирования (одинаковые модели на сырых и масштабированных данных)
scale_cmp = {}
for name, mk in [("Perceptron", lambda: Perceptron(random_state=SEED)),
                 ("MLP", lambda: MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=SEED))]:
    m_raw = mk().fit(X_train, y_train)
    m_sc = mk().fit(Xtr, y_train)
    scale_cmp[name] = {"raw": accuracy_score(y_val, m_raw.predict(X_val)),
                       "scaled": accuracy_score(y_val, m_sc.predict(Xva))}
print("scaling:", scale_cmp)
res["scaling"] = scale_cmp

# ---------- 3a. Perceptron ----------
etas = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10]
alphas_p = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
perc_eta = [fit_eval(Perceptron(eta0=e, random_state=SEED)) for e in etas]
perc_alpha = [fit_eval(Perceptron(penalty="l2", alpha=a, random_state=SEED)) for a in alphas_p]

# Совместная сетка penalty x alpha x eta0
perc_grid = []
for pen in [None, "l2", "l1", "elasticnet"]:
    for a in ([1e-4] if pen is None else alphas_p):
        for e in etas:
            r = fit_eval(Perceptron(penalty=pen, alpha=a, eta0=e, random_state=SEED))
            perc_grid.append({"penalty": str(pen), "alpha": a, "eta0": e, **r})
perc_grid = pd.DataFrame(perc_grid).sort_values(["val_acc", "val_f1"], ascending=False)
best_p = perc_grid.iloc[0]
print("best perceptron:\n", best_p)
res["perceptron"] = {"eta": dict(zip(map(str, etas), perc_eta)),
                     "alpha": dict(zip(map(str, alphas_p), perc_alpha)),
                     "top": perc_grid.head(8).to_dict(orient="records")}

# ---------- 3b. MLPClassifier ----------
lrs = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
solvers = ["sgd", "adam", "lbfgs"]
mlp_lr = {}
for s in ["sgd", "adam"]:
    mlp_lr[s] = [fit_eval(MLPClassifier(hidden_layer_sizes=(64,), solver=s, learning_rate_init=lr,
                                        max_iter=300, random_state=SEED)) for lr in lrs]
print("lr done")

alphas_m = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
mlp_alpha = [fit_eval(MLPClassifier(hidden_layer_sizes=(64,), solver="adam", alpha=a,
                                    max_iter=300, random_state=SEED)) for a in alphas_m]
print("alpha done")

mlp_solver = {s: fit_eval(MLPClassifier(hidden_layer_sizes=(64,), solver=s,
                                        learning_rate_init=0.01 if s == "sgd" else 0.001,
                                        max_iter=300, random_state=SEED)) for s in solvers}
# кривые обучения (loss по эпохам) для sgd и adam
loss_curves = {}
for s, lr in [("sgd", 0.01), ("sgd", 0.1), ("adam", 0.001), ("adam", 0.01)]:
    m = MLPClassifier(hidden_layer_sizes=(64,), solver=s, learning_rate_init=lr, max_iter=300,
                      random_state=SEED, n_iter_no_change=300, tol=0).fit(Xtr, y_train)
    loss_curves[f"{s}, lr={lr}"] = m.loss_curve_
print("solver done")

hidden = [(5,), (10,), (20,), (50,), (100,), (200,), (50, 50), (100, 50), (128, 64, 32)]
mlp_hidden = [fit_eval(MLPClassifier(hidden_layer_sizes=h, solver="adam", max_iter=300,
                                     random_state=SEED)) for h in hidden]
print("hidden done")

act = {a: fit_eval(MLPClassifier(hidden_layer_sizes=(100,), activation=a, max_iter=300,
                                 random_state=SEED)) for a in ["logistic", "tanh", "relu"]}

# Итоговый подбор: небольшая сетка вокруг лучших значений
grid = []
for h in [(100,), (200,), (100, 50)]:
    for a in [1e-4, 1e-3, 1e-2]:
        for lr in [1e-3, 3e-3]:
            r = fit_eval(MLPClassifier(hidden_layer_sizes=h, solver="adam", alpha=a,
                                       learning_rate_init=lr, max_iter=400, random_state=SEED))
            grid.append({"hidden": str(h), "alpha": a, "lr": lr, **r})
grid = pd.DataFrame(grid).sort_values(["val_acc", "val_f1"], ascending=False)
best_m = grid.iloc[0]
print("best MLP:\n", best_m)

res["mlp"] = {
    "lr": {s: dict(zip(map(str, lrs), v)) for s, v in mlp_lr.items()},
    "alpha": dict(zip(map(str, alphas_m), mlp_alpha)),
    "solver": mlp_solver,
    "hidden": dict(zip(map(str, hidden), mlp_hidden)),
    "activation": act,
    "top": grid.head(8).to_dict(orient="records"),
}

# ---------- 4. Итоговая оценка на тесте ----------
# Лучшие модели заново обучаются на train + val (масштабирование по объединённой выборке)
scaler_full = StandardScaler().fit(X_full)
Xf, Xt = scaler_full.transform(X_full), scaler_full.transform(X_test)

pen = None if best_p["penalty"] == "None" else best_p["penalty"]
final_p = Perceptron(penalty=pen, alpha=best_p["alpha"], eta0=best_p["eta0"], random_state=SEED).fit(Xf, y_full)
final_m = MLPClassifier(hidden_layer_sizes=eval(best_m["hidden"]), solver="adam", alpha=best_m["alpha"],
                        learning_rate_init=best_m["lr"], max_iter=400, random_state=SEED).fit(Xf, y_full)

final = {}
for name, m in [("Perceptron", final_p), ("MLPClassifier", final_m)]:
    p = m.predict(Xt)
    final[name] = {"acc": accuracy_score(y_test, p), "f1": f1_score(y_test, p, average="macro"),
                   "report": classification_report(y_test, p, output_dict=True),
                   "cm": confusion_matrix(y_test, p).tolist()}
    print(name, final[name]["acc"], final[name]["f1"])
res["final"] = final
res["best"] = {"perceptron": best_p.to_dict(), "mlp": best_m.to_dict()}

# ---------- Графики ----------
def two_curves(ax, x, runs, title, xlabel, logx=True):
    ax.plot(x, [r["train_acc"] for r in runs], "o-", label="train")
    ax.plot(x, [r["val_acc"] for r in runs], "s-", label="validation")
    if logx:
        ax.set_xscale("log")
    ax.set(title=title, xlabel=xlabel, ylabel="accuracy")
    ax.grid(alpha=0.3)
    ax.legend()


fig, axes = plt.subplots(1, 2, figsize=(11, 4))
two_curves(axes[0], etas, perc_eta, "Perceptron: скорость обучения eta0", "eta0")
two_curves(axes[1], alphas_p, perc_alpha, "Perceptron: L2-регуляризация alpha", "alpha")
fig.tight_layout(); fig.savefig(FIG / "perceptron.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for s, mk in [("sgd", "o-"), ("adam", "s-")]:
    axes[0].plot(lrs, [r["val_acc"] for r in mlp_lr[s]], mk, label=s)
axes[0].set_xscale("log")
axes[0].set(title="MLP: learning_rate_init (validation)", xlabel="learning_rate_init", ylabel="accuracy")
axes[0].grid(alpha=0.3); axes[0].legend()
two_curves(axes[1], alphas_m, mlp_alpha, "MLP (adam): регуляризация alpha", "alpha")
fig.tight_layout(); fig.savefig(FIG / "mlp_lr_alpha.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for k, c in loss_curves.items():
    axes[0].plot(c, label=k)
axes[0].set_yscale("log")
axes[0].set(title="MLP: функция потерь по эпохам", xlabel="эпоха", ylabel="loss (log)")
axes[0].grid(alpha=0.3); axes[0].legend()
labels = [str(h) for h in hidden]
xpos = np.arange(len(hidden))
axes[1].plot(xpos, [r["train_acc"] for r in mlp_hidden], "o-", label="train")
axes[1].plot(xpos, [r["val_acc"] for r in mlp_hidden], "s-", label="validation")
axes[1].set_xticks(xpos, labels, rotation=35, ha="right", fontsize=8)
axes[1].set(title="MLP: архитектура скрытых слоёв", ylabel="accuracy")
axes[1].grid(alpha=0.3); axes[1].legend()
fig.tight_layout(); fig.savefig(FIG / "mlp_solver_hidden.png", dpi=150)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
for ax, name in zip(axes, ["Perceptron", "MLPClassifier"]):
    cm = np.array(final[name]["cm"])
    ax.imshow(cm, cmap="Blues")
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set(title=f"{name}: accuracy {final[name]['acc']*100:.2f} %",
           xlabel="предсказанная цифра", ylabel="истинная цифра", xticks=range(10), yticks=range(10))
fig.tight_layout(); fig.savefig(FIG / "confusion.png", dpi=150)

with open(HERE / "results.json", "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print("done")
