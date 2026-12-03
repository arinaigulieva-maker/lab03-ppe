from ultralytics import YOLO
import time, numpy as np, os

# Ищем картинку для теста в тестовой папке
test_dir = "dataset/test/images"
if not os.path.exists(test_dir) or not os.listdir(test_dir):
    print(f"ОШИБКА: Нет картинок в папке {test_dir}")
    exit()

img = os.path.join(test_dir, os.listdir(test_dir)[0])

# ВАШ ПРАВИЛЬНЫЙ ПУТЬ К МОДЕЛИ
weights = "runs/detect/runs/ppe/e2-imgsz800-2/weights/best.pt"

if not os.path.exists(weights):
    print(f"ОШИБКА: Нет файла модели по пути {weights}")
    exit()

print(f"Запуск теста на модели: {weights}")
model = YOLO(weights)

# Прогрев (первый запуск всегда медленный)
model.predict(img, verbose=False)

times = []
for _ in range(20):
    t0 = time.time()
    model.predict(img, verbose=False)
    times.append((time.time() - t0) * 1000)

print(f"\n=== РЕЗУЛЬТАТ ===")
print(f"E2 (800): медиана {np.median(times):.1f} мс, p95 {np.percentile(times, 95):.1f} мс")