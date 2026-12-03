from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(
    data="dataset/data.yaml",
    epochs=10,
    imgsz=640,
    batch=16,
    seed=42,
    deterministic=True,
    project="runs/ppe",
    name="e1-opora"
)
print("E1 готово")