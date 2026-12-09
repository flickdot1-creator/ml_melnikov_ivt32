"""Лабораторная работа №1. Анализ пассажиров корабля «Титаник».

Мельников Д. А., вариант 20.
Ответы на вопросы 1-8 ноутбука Lab01.ipynb. Результаты печатаются в консоль
и сохраняются в results.json (используются при оформлении отчёта).
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
pd.set_option("display.precision", 2)

data = pd.read_csv(HERE / "titanic_train.csv", index_col="PassengerId")
print(data.head(5))
print(data.describe())

# Примеры из ноутбука
print(data[(data["Embarked"] == "C") & (data.Fare > 200)]
      .sort_values(by="Fare", ascending=False).head())


def age_category(age):
    """< 30 -> 1, 30..55 -> 2, >= 55 -> 3"""
    if age < 30:
        return 1
    elif age < 55:
        return 2
    elif age >= 55:
        return 3


data["Age_category"] = [age_category(age) for age in data.Age]
data["Age_category"] = data["Age"].apply(age_category)

res = {}

# 1. Сколько мужчин / женщин было на борту?
sex_counts = data["Sex"].value_counts()
print("\n1.", sex_counts.to_dict())
res["q1"] = sex_counts.to_dict()

# 2. Распределение Pclass, для мужчин и женщин отдельно
print("\n2.", data["Pclass"].value_counts().sort_index().to_dict())
ct = pd.crosstab(data["Pclass"], data["Sex"], margins=True, margins_name="Всего")
print(ct)
res["q2_pclass"] = data["Pclass"].value_counts().sort_index().to_dict()
res["q2_ct"] = {str(k): v for k, v in ct.to_dict(orient="index").items()}

# 3. Медиана и стандартное отклонение Fare
fare_median = round(data["Fare"].median(), 2)
fare_std = round(data["Fare"].std(), 2)
print(f"\n3. median={fare_median}, std={fare_std}")
res["q3"] = {"median": fare_median, "std": fare_std}

# 4. Средний возраст выживших и погибших
age_by_surv = data.groupby("Survived")["Age"].mean()
print("\n4.", age_by_surv.round(2).to_dict())
res["q4"] = {"died": round(age_by_surv[0], 2), "survived": round(age_by_surv[1], 2)}

# 5. Доли выживших среди молодых (< 30) и пожилых (> 60)
young = data[data["Age"] < 30]
old = data[data["Age"] > 60]
res["q5"] = {
    "young_n": len(young), "young_surv": int(young["Survived"].sum()),
    "young_rate": round(young["Survived"].mean() * 100, 1),
    "old_n": len(old), "old_surv": int(old["Survived"].sum()),
    "old_rate": round(old["Survived"].mean() * 100, 1),
}
print("\n5.", res["q5"])

# 6. Доли выживших среди мужчин и женщин
surv_by_sex = (data.groupby("Sex")["Survived"].mean() * 100).round(1)
print("\n6.", surv_by_sex.to_dict())
res["q6"] = surv_by_sex.to_dict()

# 7. Самое популярное имя среди мужчин
TITLES = {"Mr.", "Master.", "Dr.", "Rev.", "Major.", "Col.", "Capt.",
          "Don.", "Sir.", "Jonkheer.", "the"}


def first_name(full_name: str) -> str:
    # "Braund, Mr. Owen Harris" -> "Owen"
    rest = full_name.split(",", 1)[1].split()
    rest = [w for w in rest if w not in TITLES and not w.startswith("(")]
    return rest[0].strip('"') if rest else ""


male_names = data.loc[data["Sex"] == "male", "Name"].apply(first_name)
top_names = male_names.value_counts().head(5)
print("\n7.", top_names.to_dict())
res["q7"] = top_names.to_dict()

# 8. Средний возраст мужчин / женщин в зависимости от Pclass
age_sex_class = data.pivot_table(values="Age", index="Pclass", columns="Sex", aggfunc="mean")
age_class = data.groupby("Pclass")["Age"].mean()
print("\n8.\n", age_sex_class.round(2), "\n", age_class.round(2))
res["q8"] = {
    "by_sex_class": {str(k): {s: round(v, 2) for s, v in row.items()}
                     for k, row in age_sex_class.to_dict(orient="index").items()},
    "by_class": {str(k): round(v, 2) for k, v in age_class.items()},
}
res["n_rows"] = len(data)
res["age_missing"] = int(data["Age"].isna().sum())

with open(HERE / "results.json", "w", encoding="utf-8") as f:
    json.dump(res, f, ensure_ascii=False, indent=2, default=int)
