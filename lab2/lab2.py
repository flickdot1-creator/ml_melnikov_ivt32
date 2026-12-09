"""Лабораторная работа №2. Pandas и основы Python.

Мельников Д. А., вариант 20:  y = x1^2 / (1 + exp(-2 * x2)).

1. Генерация csv-файла (x1, x2, y), > 400 строк, через np.linspace.
2. Чтение файла pandas и графики y(x1) при x2 = const и y(x2) при x1 = const.
3. Среднее, минимум и максимум каждого столбца.
4. Сохранение строк, где x1 < mean(x1) или x2 < mean(x2), в новый csv.
5. 3D-график y(x1, x2) (mplot3d) в отдельном окне.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (регистрирует projection="3d")

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)


def f(x1, x2):
    return x1 ** 2 / (1 + np.exp(-2 * x2))


# 1. Генерация данных: сетка 25 x 25 = 625 строк
N = 25
x1_vals = np.linspace(-4, 4, N)
x2_vals = np.linspace(-3, 3, N)
X1, X2 = np.meshgrid(x1_vals, x2_vals)
df = pd.DataFrame({"x1": X1.ravel(), "x2": X2.ravel()})
df["y"] = f(df["x1"], df["x2"])
df.to_csv(HERE / "data.csv", index=False)
print(f"Сгенерировано строк: {len(df)}")

# 2. Чтение файла и графики сечений
data = pd.read_csv(HERE / "data.csv")
x2_const = x2_vals[16]   # 1.0
x1_const = x1_vals[18]   # 2.0
sec1 = data[np.isclose(data["x2"], x2_const)]
sec2 = data[np.isclose(data["x1"], x1_const)]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
xx = np.linspace(-4, 4, 400)
axes[0].plot(xx, f(xx, x2_const), color="tab:blue", lw=1.2, label="функция")
axes[0].scatter(sec1["x1"], sec1["y"], color="tab:red", s=18, zorder=3, label="точки из data.csv")
axes[0].set(title=f"y(x1) при x2 = {x2_const:g}", xlabel="x1", ylabel="y")
xx2 = np.linspace(-3, 3, 400)
axes[1].plot(xx2, f(x1_const, xx2), color="tab:blue", lw=1.2, label="функция")
axes[1].scatter(sec2["x2"], sec2["y"], color="tab:red", s=18, zorder=3, label="точки из data.csv")
axes[1].set(title=f"y(x2) при x1 = {x1_const:g}", xlabel="x2", ylabel="y")
for ax in axes:
    ax.grid(alpha=0.3)
    ax.legend()
fig.tight_layout()
fig.savefig(FIG / "sections.png", dpi=150)

# 3. Статистики
stats = data.agg(["mean", "min", "max"])
print(stats)

# 4. Фильтрация строк
mean_x1, mean_x2 = data["x1"].mean(), data["x2"].mean()
filtered = data[(data["x1"] < mean_x1) | (data["x2"] < mean_x2)]
filtered.to_csv(HERE / "filtered.csv", index=False)
print(f"mean x1 = {mean_x1:.3e}, mean x2 = {mean_x2:.3e}")
print(f"Отобрано строк: {len(filtered)} из {len(data)}")

# 5. 3D-график в отдельном окне
fig3d = plt.figure("3D: y = x1^2 / (1 + exp(-2*x2))", figsize=(8, 6))
ax3d = fig3d.add_subplot(111, projection="3d")
Y = data["y"].to_numpy().reshape(N, N)
surf = ax3d.plot_surface(X1, X2, Y, cmap="viridis", edgecolor="k", linewidth=0.2, alpha=0.95)
ax3d.set(xlabel="x1", ylabel="x2", zlabel="y", title="y = x1^2 / (1 + exp(-2*x2))")
ax3d.view_init(elev=28, azim=-130)
fig3d.colorbar(surf, shrink=0.6, pad=0.1, label="y")
fig3d.tight_layout()
fig3d.savefig(FIG / "surface3d.png", dpi=150)

with open(HERE / "results.json", "w", encoding="utf-8") as fh:
    json.dump({
        "n": len(data), "N": N,
        "stats": stats.to_dict(),
        "mean_x1": mean_x1, "mean_x2": mean_x2,
        "n_filtered": len(filtered),
        "x1_const": float(x1_const), "x2_const": float(x2_const),
    }, fh, ensure_ascii=False, indent=2)

plt.show()
