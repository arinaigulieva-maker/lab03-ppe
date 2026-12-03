from ultralytics import YOLO
import pandas as pd
import os

os.makedirs("reports", exist_ok=True)

results = []

paths_to_check = [
    ("E2 (800) - Реальная модель", "runs/detect/runs/ppe/e2-imgsz800-2/weights/best.pt")
]

for label, weights in paths_to_check:
    if not os.path.exists(weights):
        print(f"ВНИМАНИЕ: Нет файла по пути {weights}")
        continue
    print(f"Проверка модели: {label} ({weights})")
    model = YOLO(weights)
    m = model.val(data="dataset/data.yaml", split="test")
    results.append({
        "model": label,
        "mAP50": float(m.box.map50),
        "mAP50-95": float(m.box.map),
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
    })

if not results:
    print("ОШИБКА: Не найдено ни одной модели. Проверьте пути.")
else:
    df = pd.DataFrame(results)
    print("\n=== ИТОГОВЫЕ МЕТРИКИ ===")
    print(df.to_string(index=False))
    df.to_csv("reports/metrics_table.csv", index=False)
    print("\nТаблица сохранена в reports/metrics_table.csv")