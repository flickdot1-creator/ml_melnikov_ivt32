"""Лабораторная работа №5. Алгоритмы кластеризации данных.

Мельников Д. А., вариант 20: AAAI 2013 Accepted Papers (UCI).
150 статей конференции AAAI-2013: название, ключевые слова авторов,
тематики (Topics), высокоуровневые ключевые слова (High-Level Keyword(s)), аннотация.

Задача: сгруппировать статьи по тематике без учителя.
Метки High-Level Keyword(s) в обучении не участвуют - только для оценки (ARI, NMI, purity).

1. Векторизация текста TF-IDF, снижение размерности (LSA) и масштабирование.
2. Алгоритмы: KMeans, агломеративная (Ward и average/cosine), спектральная, GMM, DBSCAN.
3. Подбор числа кластеров и параметров, сравнение алгоритмов.
"""
import json
import re
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering, SpectralClustering, DBSCAN
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import (silhouette_score, adjusted_rand_score,
                             normalized_mutual_info_score, davies_bouldin_score)
from sklearn.metrics.cluster import contingency_matrix
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import Normalizer, StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
SEED = 20

df = pd.read_csv(HERE / "data" / "aaai2013_papers.csv")
df.columns = ["title", "keywords", "topics", "hl_keywords", "abstract"]
df = df.fillna("")
print(df.shape)


def lines(s):
    return [t.strip() for t in str(s).split("\n") if t.strip()]


# Эталонные метки: первое высокоуровневое ключевое слово статьи
df["label"] = df["hl_keywords"].apply(lambda s: lines(s)[0] if lines(s) else "-")
label_counts = df["label"].value_counts()
print(label_counts)
n_hl = df["hl_keywords"].apply(lambda s: len(lines(s)))

# Текст для кластеризации: название + ключевые слова + тематики + аннотация
# (High-Level Keyword(s) не включаем - это эталон)
def clean(s):
    return re.sub(r"\s+", " ", str(s)).strip()


df["text"] = (df["title"] + ". " + df["keywords"].str.replace("\n", "; ") + ". " +
              df["topics"].str.replace("\n", "; ") + ". " + df["abstract"]).apply(clean)

# ---------- 1. Векторизация и масштабирование ----------
tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.5,
                        sublinear_tf=True)
X_tfidf = tfidf.fit_transform(df["text"])
print("TF-IDF:", X_tfidf.shape)

N_COMP = 30
svd = TruncatedSVD(n_components=N_COMP, random_state=SEED)
X_lsa_raw = svd.fit_transform(X_tfidf)
expl = svd.explained_variance_ratio_.sum()
X_lsa = Normalizer().fit_transform(X_lsa_raw)          # L2-нормировка: евклидово ~ косинусное
X_std = StandardScaler().fit_transform(X_lsa)          # стандартизация компонент
print(f"LSA {N_COMP} компонент, объяснённая дисперсия {expl:.3f}")

y_true = df["label"].to_numpy()


def purity(y, c):
    cm = contingency_matrix(y, c)
    return cm.max(axis=0).sum() / cm.sum()


def metrics(X, labels):
    mask = labels != -1
    k = len(set(labels[mask]))
    sil = silhouette_score(X[mask], labels[mask], metric="cosine") if 1 < k < mask.sum() else np.nan
    return {"k": k, "noise": int((~mask).sum()), "silhouette": sil,
            "ari": adjusted_rand_score(y_true, labels), "nmi": normalized_mutual_info_score(y_true, labels),
            "purity": purity(y_true, labels)}


res = {"n": len(df), "tfidf_shape": list(X_tfidf.shape), "lsa_var": expl,
       "label_counts": label_counts.to_dict(), "n_hl_mean": float(n_hl.mean()),
       "n_multi_hl": int((n_hl > 1).sum())}

# ---------- Сравнение способов подготовки признаков (KMeans, k = число эталонных групп) ----------
K_TRUE = label_counts.size
prep = {
    "TF-IDF (без снижения размерности)": X_tfidf.toarray(),
    "LSA без нормировки": X_lsa_raw,
    "LSA + L2-нормировка": X_lsa,
    "LSA + L2 + StandardScaler": X_std,
}
prep_res = {}
for name, Xp in prep.items():
    lab = KMeans(K_TRUE, n_init=20, random_state=SEED).fit_predict(Xp)
    prep_res[name] = metrics(X_lsa, lab)
    print(name, prep_res[name])
res["prep"] = prep_res
X = X_lsa  # основное представление

# ---------- 2-3. Перебор числа кластеров ----------
ks = list(range(2, 21))
algos = {
    "KMeans": lambda k: KMeans(k, n_init=20, random_state=SEED).fit_predict(X),
    "Agglomerative (Ward)": lambda k: AgglomerativeClustering(k, linkage="ward").fit_predict(X),
    "Agglomerative (average, cosine)": lambda k: AgglomerativeClustering(k, linkage="average", metric="cosine").fit_predict(X),
    "Spectral": lambda k: SpectralClustering(k, affinity="nearest_neighbors", n_neighbors=10,
                                             random_state=SEED, assign_labels="cluster_qr").fit_predict(X),
    "GMM": lambda k: GaussianMixture(k, covariance_type="diag", n_init=5, random_state=SEED).fit_predict(X),
}
sweep = {a: [] for a in algos}
for a, fn in algos.items():
    for k in ks:
        sweep[a].append(metrics(X, fn(k)))
    print(a, "done")
res["sweep"] = sweep
res["ks"] = ks

# KMeans: метод локтя
inertia = [KMeans(k, n_init=20, random_state=SEED).fit(X).inertia_ for k in ks]
res["inertia"] = inertia

# DBSCAN: перебор eps и min_samples (косинусная метрика)
dbs = []
for ms in [3, 4, 5, 7]:
    for eps in np.round(np.arange(0.30, 0.86, 0.025), 3):
        lab = DBSCAN(eps=eps, min_samples=ms, metric="cosine").fit_predict(X)
        r = metrics(X, lab)
        dbs.append({"eps": float(eps), "min_samples": ms, **r})
dbs = pd.DataFrame(dbs)
res["dbscan"] = dbs.to_dict(orient="records")
cand = dbs[(dbs["k"] >= 3) & (dbs["noise"] <= 0.5 * len(df))]
best_db = cand.sort_values("ari", ascending=False).iloc[0] if len(cand) else dbs.sort_values("ari").iloc[-1]
print("DBSCAN best:\n", best_db)

# kNN-график расстояний для выбора eps
nn = NearestNeighbors(n_neighbors=5, metric="cosine").fit(X)
kdist = np.sort(nn.kneighbors(X)[0][:, -1])

# ---------- Выбор k ----------
sil_km = [r["silhouette"] for r in sweep["KMeans"]]
k_sil = ks[int(np.argmax(sil_km))]
res["k_true"] = K_TRUE
res["k_best_silhouette_kmeans"] = k_sil

final = {}
for a, fn in algos.items():
    lab = fn(K_TRUE)
    final[a] = {"params": f"k={K_TRUE}", **metrics(X, lab), "db": davies_bouldin_score(X, lab)}
lab_db = DBSCAN(eps=best_db["eps"], min_samples=int(best_db["min_samples"]), metric="cosine").fit_predict(X)
final["DBSCAN"] = {"params": f"eps={best_db['eps']}, min_samples={int(best_db['min_samples'])}", **metrics(X, lab_db),
                   "db": np.nan}
res["final"] = final
for a, r in final.items():
    print(f"{a:35s} {r}")

best_algo = max((a for a in final if a != "DBSCAN"), key=lambda a: final[a]["ari"])
labels_best = algos[best_algo](K_TRUE)
res["best_algo"] = best_algo

# Интерпретация кластеров лучшего алгоритма: топ-слова и состав эталонных групп
terms = np.array(tfidf.get_feature_names_out())
clusters = []
for c in sorted(set(labels_best)):
    idx = np.where(labels_best == c)[0]
    centroid = np.asarray(X_tfidf[idx].mean(axis=0)).ravel()
    top_terms = terms[np.argsort(centroid)[::-1][:6]].tolist()
    comp = Counter(y_true[idx]).most_common(2)
    clusters.append({"cluster": int(c), "size": len(idx), "top_terms": top_terms,
                     "main_label": comp[0][0], "main_share": comp[0][1] / len(idx),
                     "second": comp[1][0] if len(comp) > 1 else ""})
res["clusters"] = clusters
df.assign(cluster=labels_best)[["title", "label", "cluster"]].to_csv(HERE / "clusters.csv", index=False)

# ---------- Графики ----------
colors = plt.cm.tab10.colors
fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
for i, a in enumerate(algos):
    axes[0].plot(ks, [r["silhouette"] for r in sweep[a]], "o-", ms=3, color=colors[i], label=a)
    axes[1].plot(ks, [r["ari"] for r in sweep[a]], "o-", ms=3, color=colors[i], label=a)
    axes[2].plot(ks, [r["nmi"] for r in sweep[a]], "o-", ms=3, color=colors[i], label=a)
for ax, t in zip(axes, ["Silhouette (косинусная)", "ARI с эталонными группами", "NMI с эталонными группами"]):
    ax.axvline(K_TRUE, color="gray", ls=":", lw=1)
    ax.set(title=t, xlabel="число кластеров k", xticks=ks[::2])
    ax.grid(alpha=0.3)
axes[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "k_sweep.png", dpi=150)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.2))
axes[0].plot(ks, inertia, "o-")
axes[0].set(title="KMeans: метод локтя", xlabel="k", ylabel="инерция", xticks=ks[::2])
axes[0].grid(alpha=0.3)
axes[1].plot(kdist)
axes[1].set(title="Расстояние до 5-го соседа (выбор eps)", xlabel="объекты (отсортированы)", ylabel="косинусное расстояние")
axes[1].grid(alpha=0.3)
for ms in sorted(dbs["min_samples"].unique()):
    s = dbs[dbs["min_samples"] == ms]
    axes[2].plot(s["eps"], s["ari"], "o-", ms=3, label=f"min_samples={ms}")
axes[2].set(title="DBSCAN: ARI от eps", xlabel="eps", ylabel="ARI")
axes[2].grid(alpha=0.3); axes[2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "elbow_dbscan.png", dpi=150)

emb = TSNE(n_components=2, perplexity=20, metric="cosine", init="pca", random_state=SEED).fit_transform(X)
fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
labs = sorted(set(y_true))
cmap = plt.cm.tab20
for i, l in enumerate(labs):
    m = y_true == l
    axes[0].scatter(emb[m, 0], emb[m, 1], s=22, color=cmap(i % 20), label=f"{l} ({m.sum()})")
axes[0].set(title="Эталонные группы (High-Level Keyword)", xticks=[], yticks=[])
axes[0].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(-0.02, -0.02), ncol=2, frameon=False)
for c in sorted(set(labels_best)):
    m = labels_best == c
    axes[1].scatter(emb[m, 0], emb[m, 1], s=22, color=cmap(c % 20), label=f"кластер {c} ({m.sum()})")
axes[1].set(title=f"{best_algo}, k={K_TRUE}", xticks=[], yticks=[])
axes[1].legend(fontsize=6.5, loc="upper left", bbox_to_anchor=(-0.02, -0.02), ncol=3, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "tsne.png", dpi=150, bbox_inches="tight")

cm = pd.crosstab(pd.Series(y_true, name="группа"), pd.Series(labels_best, name="кластер"))
fig, ax = plt.subplots(figsize=(10, 5.5))
ax.imshow(cm.to_numpy(), cmap="Blues", aspect="auto")
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        v = cm.iat[i, j]
        if v:
            ax.text(j, i, v, ha="center", va="center", fontsize=8,
                    color="white" if v > cm.to_numpy().max() / 2 else "black")
ax.set_xticks(range(cm.shape[1]), cm.columns)
ax.set_yticks(range(cm.shape[0]), cm.index, fontsize=8)
ax.set(xlabel="кластер", title=f"Состав кластеров ({best_algo}) по эталонным группам")
fig.tight_layout(); fig.savefig(FIG / "contingency.png", dpi=150)

with open(HERE / "results.json", "w", encoding="utf-8") as fh:
    json.dump(res, fh, ensure_ascii=False, indent=2,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("done")
