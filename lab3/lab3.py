"""Лабораторная работа №3. Линейная регрессия.

Мельников Д. А., вариант 20: SML2010 (UCI) - данные «умного дома»
(Universidad CEU Cardenal Herrera, 2012). Задача - прогноз температуры
в столовой (Temperature_Comedor_Sensor) по погодным и внутренним датчикам.

1. Собственная функция разделения выборки на train / test (без train_test_split).
2. LinearRegression по обучающей выборке.
3. Проверка точности на тестовой выборке (R², MSE, MAE).
4. Полиномиальная регрессия, графики точности от степени полинома.
5. Регуляризация (Ridge, Lasso), графики точности от коэффициента alpha.
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
SEED = 20

# ---------- Загрузка данных ----------
with open(DATA / "NEW-DATA-1.T15.txt", encoding="utf-8") as fh:
    header = fh.readline().lstrip("#").split()
names = [h.split(":", 1)[1] for h in header]
parts = [pd.read_csv(DATA / fn, sep=r"\s+", comment="#", header=None, names=names)
         for fn in ["NEW-DATA-1.T15.txt", "NEW-DATA-2.T15.txt"]]
df = pd.concat(parts, ignore_index=True)
df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M")
print(df.shape, df["datetime"].min(), df["datetime"].max())

TARGET = "Temperature_Comedor_Sensor"
# Вторая внутренняя температура (спальня) - фактически ещё одна целевая
# переменная, её не используем как признак, чтобы не было «подсказки».
drop = ["Date", "Time", "datetime", TARGET, "Temperature_Habitacion_Sensor"]
const_cols = [c for c in df.columns if c not in drop and df[c].nunique() <= 1]
print("Постоянные столбцы (исключены):", const_cols)

hour = df["datetime"].dt.hour + df["datetime"].dt.minute / 60
df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
features = [c for c in df.columns if c not in drop + const_cols + ["Day_Of_Week"]] + ["Day_Of_Week"]
X = df[features].to_numpy(float)
y = df[TARGET].to_numpy(float)
print("Признаков:", len(features), features)
print("Пропусков:", int(df[features + [TARGET]].isna().sum().sum()))


# ---------- 1. Собственное разбиение ----------
def split_train_test(X, y, test_size=0.2, seed=0):
    """Перемешивает индексы и делит выборку без train_test_split."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    n_test = int(round(len(X) * test_size))
    test_idx, train_idx = idx[:n_test], idx[n_test:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx], train_idx, test_idx


X_train, X_test, y_train, y_test, tr_idx, te_idx = split_train_test(X, y, 0.2, SEED)
df.iloc[tr_idx].to_csv(DATA / "train.csv", index=False)
df.iloc[te_idx].to_csv(DATA / "test.csv", index=False)
print(f"train={len(X_train)}, test={len(X_test)}")


def scores(model):
    p_tr, p_te = model.predict(X_train), model.predict(X_test)
    return {"r2_train": r2_score(y_train, p_tr), "r2_test": r2_score(y_test, p_te),
            "mse_train": mean_squared_error(y_train, p_tr), "mse_test": mean_squared_error(y_test, p_te),
            "mae_test": mean_absolute_error(y_test, p_te)}


res = {"n": len(df), "n_train": len(X_train), "n_test": len(X_test), "features": features,
       "const_cols": const_cols, "period": [str(df["datetime"].min()), str(df["datetime"].max())],
       "target_stats": df[TARGET].describe().to_dict()}

# ---------- 2-3. Линейная регрессия ----------
lin = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
res["linear"] = scores(lin)
coef = pd.Series(lin[-1].coef_, index=features).sort_values(key=np.abs, ascending=False)
res["linear_coef"] = coef.round(3).to_dict()
print("Linear:", res["linear"])

# ---------- 4. Полиномиальная регрессия ----------
degrees = [1, 2, 3, 4]
poly = []
for d in degrees:
    m = make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False),
                      StandardScaler(), LinearRegression()).fit(X_train, y_train)
    r = scores(m)
    r["n_features"] = int(m[1].n_output_features_)
    poly.append(r)
    print("degree", d, r)
res["poly"] = dict(zip(map(str, degrees), poly))

# ---------- 5. Регуляризация ----------
alphas = np.logspace(-4, 3, 15)
reg = {}
for deg in [2, 3]:
    for name, cls in [("Ridge", Ridge), ("Lasso", Lasso)]:
        if name == "Lasso" and deg == 3:
            continue
        rows = []
        for a in alphas:
            kw = {"max_iter": 20000} if name == "Lasso" else {}
            m = make_pipeline(StandardScaler(), PolynomialFeatures(deg, include_bias=False),
                              StandardScaler(), cls(alpha=a, **kw)).fit(X_train, y_train)
            r = scores(m)
            if name == "Lasso":
                r["nonzero"] = int(np.sum(m[-1].coef_ != 0))
            rows.append(r)
        reg[f"{name}_deg{deg}"] = rows
        best = int(np.argmax([r["r2_test"] for r in rows]))
        print(f"{name} deg{deg}: best alpha={alphas[best]:.4g}", rows[best])

# Выбор alpha без участия теста: 5-кратная кросс-валидация на train (своя реализация)
def cv_r2(make_model, X, y, k=5, seed=SEED):
    idx = np.random.default_rng(seed).permutation(len(X))
    folds = np.array_split(idx, k)
    out = []
    for i in range(k):
        va = folds[i]
        tr = np.concatenate([folds[j] for j in range(k) if j != i])
        m = make_model().fit(X[tr], y[tr])
        out.append(r2_score(y[va], m.predict(X[va])))
    return float(np.mean(out))


cv = []
for a in alphas:
    cv.append(cv_r2(lambda: make_pipeline(StandardScaler(), PolynomialFeatures(3, include_bias=False),
                                          StandardScaler(), Ridge(alpha=a)), X_train, y_train))
best_alpha = float(alphas[int(np.argmax(cv))])
final = make_pipeline(StandardScaler(), PolynomialFeatures(3, include_bias=False),
                      StandardScaler(), Ridge(alpha=best_alpha)).fit(X_train, y_train)
res["ridge_cv"] = {"alphas": alphas.tolist(), "cv_r2": cv, "best_alpha": best_alpha, "final": scores(final)}
res["reg"] = {k: v for k, v in reg.items()}

# Дополнительная проверка: хронологическое разбиение (последние 20 % по времени - тест).
# Соседние 15-минутные замеры почти одинаковы, поэтому случайное разбиение даёт
# оптимистичную оценку; хронологическое показывает качество прогноза «вперёд».
order_t = np.argsort(df["datetime"].to_numpy())
cut = int(len(order_t) * 0.8)
trc, tec = order_t[:cut], order_t[cut:]
chrono = {}
for name, mk in [("linear", lambda: make_pipeline(StandardScaler(), LinearRegression())),
                 ("ridge_deg2", lambda: make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False),
                                                      StandardScaler(), Ridge(alpha=10.0))),
                 ("ridge_deg3_best", lambda: make_pipeline(StandardScaler(), PolynomialFeatures(3, include_bias=False),
                                                           StandardScaler(), Ridge(alpha=best_alpha)))]:
    m = mk().fit(X[trc], y[trc])
    chrono[name] = {"r2_test": r2_score(y[tec], m.predict(X[tec])),
                    "mae_test": mean_absolute_error(y[tec], m.predict(X[tec]))}
res["chrono"] = chrono
res["chrono_split"] = [str(df["datetime"].iloc[tec].min()), str(df["datetime"].iloc[tec].max())]
print("chronological:", chrono)
res["alphas"] = alphas.tolist()
print("Ridge deg3 CV best alpha:", best_alpha, res["ridge_cv"]["final"])

# ---------- Графики ----------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(degrees, [r["r2_train"] for r in poly], "o-", label="train")
axes[0].plot(degrees, [r["r2_test"] for r in poly], "s-", label="test")
axes[0].set(title="R² от степени полинома", xlabel="степень", ylabel="R²", xticks=degrees)
axes[1].plot(degrees, [r["mse_train"] for r in poly], "o-", label="train")
axes[1].plot(degrees, [r["mse_test"] for r in poly], "s-", label="test")
axes[1].set(title="MSE от степени полинома", xlabel="степень", ylabel="MSE, °C²", xticks=degrees, yscale="log")
for ax in axes:
    ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "poly_degree.png", dpi=150)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, key, title in zip(axes, ["Ridge_deg2", "Lasso_deg2", "Ridge_deg3"],
                          ["Ridge, степень 2", "Lasso, степень 2", "Ridge, степень 3"]):
    rows = reg[key]
    ax.plot(alphas, [r["r2_train"] for r in rows], "o-", label="train")
    ax.plot(alphas, [r["r2_test"] for r in rows], "s-", label="test")
    if key == "Ridge_deg3":
        ax.plot(alphas, cv, "^--", label="CV на train")
    ax.set(title=title, xlabel="alpha", ylabel="R²", xscale="log")
    lo = min(min(r["r2_test"] for r in rows), min(r["r2_train"] for r in rows))
    ax.set_ylim(max(lo - 0.02, 0.5), 1.0)
    ax.grid(alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "regularization.png", dpi=150)

p = final.predict(X_test)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
axes[0].scatter(y_test, p, s=8, alpha=0.6)
lims = [y.min() - 0.5, y.max() + 0.5]
axes[0].plot(lims, lims, "k--", lw=1)
axes[0].set(title="Тест: факт и прогноз", xlabel="фактическая T, °C", ylabel="прогноз T, °C", xlim=lims, ylim=lims)
axes[0].grid(alpha=0.3)
order = np.argsort(df["datetime"].to_numpy()[te_idx])
t = df["datetime"].to_numpy()[te_idx][order]
axes[1].plot(t, y_test[order], ".", ms=3, label="факт")
axes[1].plot(t, p[order], ".", ms=3, label="прогноз")
axes[1].set(title="Тестовые точки во времени", ylabel="T, °C")
axes[1].tick_params(axis="x", rotation=30)
axes[1].grid(alpha=0.3); axes[1].legend(markerscale=4)
fig.tight_layout(); fig.savefig(FIG / "prediction.png", dpi=150)

with open(HERE / "results.json", "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2, default=float)
print("done")
