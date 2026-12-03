from ultralytics import YOLO
import cv2, os, random

# ПРАВИЛЬНЫЙ ПУТЬ К ВАШЕЙ МОДЕЛИ
model = YOLO("runs/detect/runs/ppe/e2-imgsz800-2/weights/best.pt")

test_dir = "dataset/test/images"
out_dir = "reports/errors"
os.makedirs(out_dir, exist_ok=True)

imgs = [f for f in os.listdir(test_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
random.shuffle(imgs)

saved = 0
for fname in imgs[:50]:
    r = model.predict(os.path.join(test_dir, fname), conf=0.25, verbose=False)[0]
    if len(r.boxes) > 0:
        cv2.imwrite(os.path.join(out_dir, f"pred_{fname}"), r.plot())
        saved += 1
    if saved >= 15:
        break
print(f"Сохранено {saved} картинок в {out_dir}")