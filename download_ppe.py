from datasets import load_dataset
import os

print("1. Загружаем датасет с Hugging Face...")
dataset = load_dataset("keremberke/protective-equipment-detection", name="full", trust_remote_code=True)

print("2. Создаем папки...")
base_dir = "dataset"
for split in ['train', 'validation', 'test']:
    os.makedirs(os.path.join(base_dir, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(base_dir, split, "labels"), exist_ok=True)

print("3. Сохраняем картинки и разметку...")
for split in ['train', 'validation', 'test']:
    print(f"   Обработка {split}...")
    split_data = dataset[split]
    
    for i, item in enumerate(split_data):
        img = item['image']
        img_name = f"{split}_{i:05d}.jpg"
        img_path = os.path.join(base_dir, split, "images", img_name)
        img.save(img_path)
        
        label_name = f"{split}_{i:05d}.txt"
        label_path = os.path.join(base_dir, split, "labels", label_name)
        
        with open(label_path, 'w') as f:
            # Объекты могут быть в item['objects'] (список словарей) 
            # или в item['objects']['bbox'] и item['objects']['category']
            objects = item.get('objects', [])
            
            if isinstance(objects, dict):
                # Если формат словаря (COCO-style)
                bboxes = objects.get('bbox', [])
                categories = objects.get('category', [])
                for bbox, category in zip(bboxes, categories):
                    img_w, img_h = img.size
                    x_min, y_min, w, h = bbox  # В COCO ширина и высота, а не x_max, y_max
                    x_center = x_min + w / 2.0
                    y_center = y_min + h / 2.0
                    f.write(f"{category} {x_center/img_w:.6f} {y_center/img_h:.6f} {w/img_w:.6f} {h/img_h:.6f}\n")
            elif isinstance(objects, list):
                # Если формат списка словарей
                for obj in objects:
                    bbox = obj['bbox'] # [x_min, y_min, width, height]
                    category = obj['category']
                    img_w, img_h = img.size
                    x_min, y_min, w, h = bbox
                    x_center = x_min + w / 2.0
                    y_center = y_min + h / 2.0
                    f.write(f"{category} {x_center/img_w:.6f} {y_center/img_h:.6f} {w/img_w:.6f} {h/img_h:.6f}\n")

print("4. Создаем файл конфигурации data.yaml...")
yaml_content = """path: ./dataset
train: train/images
val: validation/images
test: test/images

names:
  0: glove
  1: goggles
  2: helmet
  3: mask
  4: no_glove
  5: no_goggles
  6: no_helmet
  7: no_mask
  8: no_shoes
  9: shoes
"""
with open(os.path.join(base_dir, "data.yaml"), "w") as f:
    f.write(yaml_content)

print("\n✅ ГОТОВО! Датасет скачан и подготовлен.")
print("Теперь запускай обучение!")