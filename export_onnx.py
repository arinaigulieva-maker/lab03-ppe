from ultralytics import YOLO
model = YOLO("runs/detect/runs/ppe/e2-imgsz800-2/weights/best.pt")
path = model.export(format="onnx")
print("ONNX:", path)