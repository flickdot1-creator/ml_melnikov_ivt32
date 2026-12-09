"""Прогоняет predict.py во всех режимах и сохраняет результаты для отчёта (model/test_metrics.json, model/demo.json)."""
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(HERE / ".keras"))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import keras

import predict as P

model = keras.models.load_model(P.MODEL)
P.eval_test(model, HERE / "model" / "test_metrics.json")

files = sorted((HERE / "samples").glob("*/*.png"))
xs = np.stack([P.load_image(f) for f in files])
pred = model.predict(xs, verbose=0).argmax(1)
true = np.array([P.EN.index(f.parent.name) for f in files])
P.eval_dir(model, HERE / "samples")

# пример распознавания одного файла: первый верно распознанный корабль
ok = [f for f, t, p in zip(files, true, pred) if t == p and f.parent.name == "ship"] or list(files)
example = ok[0]
name, prob = P.predict_image(model, example, save=HERE / "figures" / "predict_example.png")
json.dump({"dir_correct": int((pred == true).sum()), "dir_total": len(files),
           "image": f"samples/{example.parent.name}/{example.name}", "pred": name, "prob": prob},
          open(HERE / "model" / "demo.json", "w", encoding="utf-8"), indent=2)
