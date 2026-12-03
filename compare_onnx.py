from ultralytics import YOLO
import time, numpy as np, os

pt = YOLO("runs/detect/runs/ppe/e2-imgsz800-2/weights/best.pt")
onnx = YOLO("runs/detect/runs/ppe/e2-imgsz800-2/weights/best.onnx")

test_dir = "dataset/test/images"
img = os.path.join(test_dir, os.listdir(test_dir)[0])

def bench(m):
    m.predict(img, verbose=False)
    ts = []
    for _ in range(20):
        t0 = time.time()
        m.predict(img, verbose=False)
        ts.append((time.time() - t0) * 1000)
    return np.median(ts)

print(f".pt: {bench(pt):.1f} мс")
print(f"ONNX: {bench(onnx):.1f} мс")

r_pt = pt.predict(img, verbose=False)[0]
r_onnx = onnx.predict(img, verbose=False)[0]
print(f".pt объектов: {len(r_pt.boxes)}, ONNX объектов: {len(r_onnx.boxes)}")
