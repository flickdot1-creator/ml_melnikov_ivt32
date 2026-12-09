"""Создаёт lab1.ipynb: исходный ноутбук курса Lab01.ipynb с заполненными ячейками «# You code here»."""
import sys
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
src = Path(sys.argv[1])  # путь к Lab01.ipynb из репозитория курса

ANSWERS = [
    # 1
    """data['Sex'].value_counts()""",
    # 2
    """print(data['Pclass'].value_counts().sort_index())
pd.crosstab(data['Pclass'], data['Sex'], margins=True)""",
    # 3
    """print('Медиана:', round(data['Fare'].median(), 2))
print('Стандартное отклонение:', round(data['Fare'].std(), 2))""",
    # 4
    """age_by_surv = data.groupby('Survived')['Age'].mean()
print(age_by_surv)
print('Средний возраст выживших выше:', age_by_surv[1] > age_by_surv[0])""",
    # 5
    """young = data[data['Age'] < 30]
old = data[data['Age'] > 60]
print(f"Моложе 30: {young['Survived'].mean():.1%}  ({young['Survived'].sum()} из {len(young)})")
print(f"Старше 60: {old['Survived'].mean():.1%}  ({old['Survived'].sum()} из {len(old)})")""",
    # 6
    """data.groupby('Sex')['Survived'].mean().map('{:.1%}'.format)""",
    # 7
    """TITLES = {'Mr.', 'Master.', 'Dr.', 'Rev.', 'Major.', 'Col.', 'Capt.',
          'Don.', 'Sir.', 'Jonkheer.', 'the'}

def first_name(full_name):
    rest = full_name.split(',', 1)[1].split()
    rest = [w for w in rest if w not in TITLES and not w.startswith('(')]
    return rest[0].strip('"') if rest else ''

data.loc[data['Sex'] == 'male', 'Name'].apply(first_name).value_counts().head()""",
    # 8
    """print(data.pivot_table(values='Age', index='Pclass', columns='Sex', aggfunc='mean'))
data.groupby('Pclass')['Age'].mean()""",
]

nb = nbformat.read(src, as_version=4)
i = 0
for cell in nb.cells:
    if cell.cell_type == "code" and cell.source.strip() == "# You code here":
        cell.source = ANSWERS[i]
        i += 1
    if cell.cell_type == "code":
        cell.outputs = []
        cell.execution_count = None
assert i == len(ANSWERS), i
author = nbformat.v4.new_markdown_cell("**Выполнил:** Мельников Д. А., ИВТИИбд-32, вариант 20")
if nb.nbformat_minor < 5:
    author.pop("id", None)
nb.cells.insert(1, author)
nbformat.write(nb, HERE / "lab1.ipynb")
print("lab1.ipynb создан")
