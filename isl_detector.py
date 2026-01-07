# ----------------------------------------------------------
#  INDIAN SIGN LANGUAGE DETECTOR - FULL FIXED VERSION
# ----------------------------------------------------------
#  Includes:
#   - Safe training settings for GTX 1650 (4GB VRAM)
#   - Corrected img_size
#   - Local weight loading
#   - No disk overflow on C:
#   - Stable and optimized training/inference
# ----------------------------------------------------------

import os
import shutil
import yaml
from pathlib import Path
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import albumentations as A
from tqdm import tqdm

# ==========================================================
# PART 1: DATA PREPARATION
# ==========================================================

class ISLDatasetPreparator:
    def __init__(self, source_path, output_path='isl_dataset'):
        self.source_path = Path(source_path)
        self.output_path = Path(output_path)
        self.classes = []

        self.augmentation = A.Compose([
            A.RandomBrightnessContrast(p=0.5),
            A.HueSaturationValue(p=0.3),
            A.GaussNoise(p=0.2),
            A.MotionBlur(p=0.2),
            A.RandomGamma(p=0.2),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

    def prepare_dataset(self, augment=True, augment_factor=2):

        print("🔄 Starting enhanced dataset preparation...")

        dirs = ['train/images', 'train/labels', 'val/images', 'val/labels',
                'test/images', 'test/labels']
        for d in dirs:
            (self.output_path / d).mkdir(parents=True, exist_ok=True)

        self.classes = sorted([d.name for d in self.source_path.iterdir() if d.is_dir()])
        print(f"📚 Found {len(self.classes)} classes: {self.classes[:5]}...")

        all_data = []
        for class_idx, class_name in enumerate(self.classes):
            class_folder = self.source_path / class_name
            images = list(class_folder.glob('*.jpg')) + list(class_folder.glob('*.png')) + list(class_folder.glob('*.jpeg'))

            for img_path in images:
                all_data.append((img_path, class_idx, class_name))

            print(f"  ✓ {class_name}: {len(images)} images")

        train_data, temp_data = train_test_split(all_data, test_size=0.3, random_state=42, stratify=[c[1] for c in all_data])
        val_data, test_data = train_test_split(temp_data, test_size=0.33, random_state=42, stratify=[c[1] for c in temp_data])

        print(f"\n📊 Dataset split:")
        print(f"  Train: {len(train_data)} images")
        print(f"  Val:   {len(val_data)} images")
        print(f"  Test:  {len(test_data)} images")

        self._process_split(train_data, 'train', augment=True, augment_factor=augment_factor)
        self._process_split(val_data,   'val',   augment=False)
        self._process_split(test_data,  'test',  augment=False)

        self._create_yaml()

        print("\n✅ Dataset preparation complete!")
        print(f"📁 Dataset saved to: {self.output_path.absolute()}")

    def _process_split(self, data, split_name, augment=False, augment_factor=2):

        print(f"\n🔄 Processing {split_name} split...")
        for idx, (img_path, class_idx, class_name) in enumerate(tqdm(data, desc=f"{split_name}")):

            img = cv2.imread(str(img_path))
            if img is None:
                continue

            new_img_name = f"{class_name}_{idx}{img_path.suffix}"
            dst_img = self.output_path / split_name / 'images' / new_img_name
            cv2.imwrite(str(dst_img), img)

            label_content = f"{class_idx} 0.5 0.5 1.0 1.0\n"
            label_file = self.output_path / split_name / 'labels' / f"{new_img_name.rsplit('.',1)[0]}.txt"
            label_file.write_text(label_content)

            if augment and split_name == 'train':
                for aug_idx in range(augment_factor):
                    try:
                        augmented = self.augmentation(image=img, bboxes=[[0.5,0.5,1.0,1.0]], class_labels=[class_idx])
                        aug_img = augmented['image']

                        aug_name = f"{class_name}_{idx}_aug{aug_idx}{img_path.suffix}"
                        aug_dst = self.output_path / split_name / 'images' / aug_name
                        cv2.imwrite(str(aug_dst), aug_img)

                        aug_label = self.output_path / split_name / 'labels' / f"{aug_name.rsplit('.',1)[0]}.txt"
                        aug_label.write_text(label_content)

                    except:
                        continue

    def _create_yaml(self):
        yaml_content = {
            'path': str(self.output_path.absolute()),
            'train': 'train/images',
            'val':   'val/images',
            'test':  'test/images',
            'nc': len(self.classes),
            'names': self.classes
        }

        yaml_path = self.output_path / 'data.yaml'
        with open(yaml_path, 'w') as f:
            yaml.dump(yaml_content, f, sort_keys=False)

        print(f"\n📝 Created data.yaml with {len(self.classes)} classes")


# ==========================================================
# PART 2: TRAINING (FIXED)
# ==========================================================

class ISLTrainer:
    def __init__(self, data_yaml_path):
        self.data_yaml = data_yaml_path

    def train(self, model_size='s', epochs=30, img_size=416, batch_size=2, device=None):

        try:
            from ultralytics import YOLO
        except:
            print("❌ Install dependencies: pip install ultralytics albumentations")
            return

        import torch
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'

        device_arg = device

        print(f"\n🚀 Starting YOLOv8{model_size} training...")
        print(f"  - Epochs: {epochs}")
        print(f"  - img_size: {img_size}")
        print(f"  - batch: {batch_size}")
        print(f"  - device: {device_arg}")

        # Load safest weights
        weights_path = f"yolov8{model_size}.pt"

        try:
            model = YOLO(weights_path)
        except Exception as e:
            print(f"❌ ERROR loading model: {e}")
            return

        try:
            model.train(
                data=self.data_yaml,
                epochs=epochs,
                imgsz=img_size,
                batch=batch_size,
                device=device_arg,
                name='isl_yolov8_best',

                # Reduce VRAM usage
                cache=False,
                workers=0,

                # Augmentation
                flipud=0.0,
                fliplr=0.5,
                mosaic=1.0,
                mixup=0.1
            )

        except Exception as e:
            print(f"❌ Training failed: {e}")
            print("👉 Try reducing img_size or batch_size.")
            return

        print("\n✅ Training complete!")


# ==========================================================
# PART 3: REAL-TIME DETECTION
# ==========================================================

class ISLRealTimeDetector:
    def __init__(self, model_path='runs/detect/isl_yolov8_best/weights/best.pt'):

        from ultralytics import YOLO
        self.model = YOLO(model_path)

        try:
            self.model.fuse()
        except:
            pass

        print(f"✅ Loaded model: {model_path}")

    def detect_webcam(self, conf_threshold=0.6):

        cap = cv2.VideoCapture(0)
        print("\n🎥 Webcam detection started — press Q to exit")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = self.model(frame, conf=conf_threshold, verbose=False)
            annotated = results[0].plot()

            cv2.imshow("ISL Detection", annotated)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


# ==========================================================
# MAIN EXECUTION
# ==========================================================

if __name__ == "__main__":

    SOURCE_PATH = r"C:\Users\User\OneDrive\Desktop\AIML_PROJECT\images for phrases"
    DATASET_PATH = 'isl_dataset'

    print("=" * 70)
    print("🇮🇳 INDIAN SIGN LANGUAGE - OPTIMIZED MODEL")
    print("=" * 70)

    # -------- Step 1 --------
    print("\n[STEP 1/3] Dataset Preparation")
    preparator = ISLDatasetPreparator(SOURCE_PATH, DATASET_PATH)
    preparator.prepare_dataset(augment=True, augment_factor=3)

    # -------- Step 2 --------
    print("\n[STEP 2/3] Training Your Model")
    resp = input("Start training? (y/n): ")

    if resp.lower() == 'y':
        trainer = ISLTrainer(f"{DATASET_PATH}/data.yaml")
        trainer.train(model_size='s', epochs=30, img_size=416, batch_size=2)
    else:
        print("⏭ Training skipped")

    # -------- Step 3 --------
    print("\n[STEP 3/3] Real-Time Detection")
    resp = input("Start detection? (y/n): ")

    if resp.lower() == 'y':
        detector = ISLRealTimeDetector(
             model_path=r"C:\Users\User\OneDrive\Desktop\AIML_PROJECT\runs\detect\isl_yolov8_best4\weights\best.pt"
        )
        
        detector.detect_webcam(conf_threshold=0.6)



