# Лабораторные работы по машинному обучению

Мельников Д. А., группа ИВТИИбд-32, вариант 20.
Задания: https://github.com/ulstu/ml/tree/master/ml_course_ru/assignments/ml

| № | Тема | Данные (вариант 20) | Код | Отчёт |
|---|------|---------------------|-----|-------|
| 1 | Анализ пассажиров «Титаника» | titanic_train.csv | `lab1/lab1.ipynb`, `lab1/lab1.py` | `lab1/lab1.docx` |
| 2 | Pandas и основы Python | y = x1^2 / (1 + exp(-2*x2)) | `lab2/lab2.py` | `lab2/lab2.docx` |
| 3 | Линейная регрессия | SML2010 (UCI) | `lab3/lab3.py` | `lab3/lab3.docx` |
| 4 | Основы нейронных сетей | Pen-Based Recognition of Handwritten Digits (UCI) | `lab4/lab4.py` | `lab4/lab4.docx` |
| 5 | Алгоритмы кластеризации | AAAI 2013 Accepted Papers (UCI) | `lab5/lab5.py` | `lab5/lab5.docx` |
| 6 | Свёрточные сети | CIFAR-10 | `lab6/train_cnn.py`, `lab6/predict.py` | `lab6/lab6.docx` |

## Запуск

```powershell
.venv\Scripts\python.exe lab3\lab3.py        # пересчитать эксперименты и графики
.venv\Scripts\python.exe lab3\report.py      # пересобрать отчёт docx
```

ЛР6:

```powershell
cd lab6
..\.venv\Scripts\python.exe train_cnn.py --epochs 30     # обучение, модель -> model/cifar10_cnn.keras
..\.venv\Scripts\python.exe predict.py --test             # точность на тестовой выборке
..\.venv\Scripts\python.exe predict.py --dir samples      # точность на папке с картинками
..\.venv\Scripts\python.exe predict.py --image путь\к\фото.jpg --show
```

Зависимости: numpy, pandas, matplotlib, scikit-learn, tensorflow (Keras 3), python-docx, nbformat/nbconvert.
