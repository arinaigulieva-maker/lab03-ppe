from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(
    data="dataset/data.yaml",
    epochs=10,
    imgsz=800,
    batch=8,
    seed=42,
    deterministic=True,
    project="runs/ppe",
    name="e2-imgsz800"
)
print("E2 готово")