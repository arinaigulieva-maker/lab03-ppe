from ultralytics import YOLO
import csv

model = YOLO("runs/detect/runs/ppe/e2-imgsz800-2/weights/best.pt")

# Валидация на тестовой выборке: таблица по классам выведется в консоль
metrics = model.val(data="dataset/data.yaml", split="val", imgsz=800, verbose=True)


# Сохраняем метрики по классам в CSV
names = model.names
rows = []
for i, c in enumerate(metrics.box.ap_class_index):
    rows.append({
        "class": names[int(c)],
        "precision": round(float(metrics.box.p[i]), 4),
        "recall": round(float(metrics.box.r[i]), 4),
        "mAP50": round(float(metrics.box.ap50[i]), 4),
        "mAP50-95": round(float(metrics.box.ap[i]), 4),
    })

with open("reports/metrics_per_class.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["class", "precision", "recall", "mAP50", "mAP50-95"])
    w.writeheader()
    w.writerows(rows)

print("Сохранено: reports/metrics_per_class.csv")
