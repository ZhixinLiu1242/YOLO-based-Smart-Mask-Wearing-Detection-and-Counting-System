import os
import cv2
import zipfile
import xml.etree.ElementTree as ET
import numpy as np
import yaml
import torch
from torchvision import transforms
from ultralytics import YOLO
import shutil
from pathlib import Path

# -------------------------------
# 0. 全局配置
# -------------------------------
CLS2ID = {'with_mask': 0, 'without_mask': 1, 'mask_weared_incorrect': 2}
DATA_DIR = "MaskedFace"
YOLO_DIR = "YOLOData"
OUTPUT_DIR = "data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------------------------------
# 1. 解压数据集
# -------------------------------
def unzip_dataset(zip_path="MaskedFace.zip", extract_to=DATA_DIR):
    if not os.path.exists(DATA_DIR):
        print("解压数据集...")
        with zipfile.ZipFile(zip_path, 'r') as zf:
            zf.extractall(extract_to)
        print(f"数据集已解压到 {extract_to}")
    else:
        print("数据集已存在，跳过解压。")

# -------------------------------
# 2. VOC → YOLO 标签转换
# -------------------------------
def voc_to_yolo(images_dir, ann_dir, out_img_dir, out_lbl_dir):
    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_lbl_dir, exist_ok=True)

    for fn in sorted(os.listdir(images_dir)):
        if not fn.endswith(".png"):
            continue
        img_path = os.path.join(images_dir, fn)
        xml_path = os.path.join(ann_dir, fn.replace(".png", ".xml"))
        if not os.path.exists(xml_path):
            print("缺少标注文件:", xml_path)
            continue

        img = cv2.imread(img_path)
        h, w = img.shape[:2]
        tree = ET.parse(xml_path)
        root = tree.getroot()
        lines = []
        for obj in root.findall('object'):
            name = obj.find('name').text
            if name not in CLS2ID:
                continue
            bb = obj.find('bndbox')
            xmin, ymin = float(bb.find('xmin').text), float(bb.find('ymin').text)
            xmax, ymax = float(bb.find('xmax').text), float(bb.find('ymax').text)
            xc = (xmin + xmax) / 2.0 / w
            yc = (ymin + ymax) / 2.0 / h
            bw = (xmax - xmin) / w
            bh = (ymax - ymin) / h
            lines.append(f"{CLS2ID[name]} {xc} {yc} {bw} {bh}")
        cv2.imwrite(os.path.join(out_img_dir, fn), img)
        with open(os.path.join(out_lbl_dir, fn.replace(".png", ".txt")), "w") as f:
            f.write("\n".join(lines))

def prepare_yolo_data():
    print("转换数据格式为 YOLO 格式...")
    voc_to_yolo(f"{DATA_DIR}/train", f"{DATA_DIR}/train",
                f"{YOLO_DIR}/images/train", f"{YOLO_DIR}/labels/train")
    voc_to_yolo(f"{DATA_DIR}/val", f"{DATA_DIR}/val",
                f"{YOLO_DIR}/images/val", f"{YOLO_DIR}/labels/val")

    data_yaml = {
        "train": os.path.abspath(f"{YOLO_DIR}/images/train"),
        "val": os.path.abspath(f"{YOLO_DIR}/images/val"),
        "names": ["with_mask", "without_mask", "mask_weared_incorrect"]
    }
    with open(f"{YOLO_DIR}/data.yaml", "w") as f:
        yaml.safe_dump(data_yaml, f)
    print("已生成 YOLOData/data.yaml")

# -------------------------------
# 3. 训练 YOLO 模型
# -------------------------------
def train_yolo():
    print("开始训练 YOLO...")
    model = YOLO("yolov8n.pt")  # 可换 yolov8s.pt
    model.train(
        data=f"{YOLO_DIR}/data.yaml",
        epochs=30,
        imgsz=640,
        batch=16,
        device=0 if torch.cuda.is_available() else "cpu",
        project="runs",
        name="mask_count"
    )
    best = Path("runs/mask_count/weights/best.pt")
    shutil.copy(best, f"{OUTPUT_DIR}/weights_counting.pt")
    print("最优权重已保存到 data/weights_counting.pth")

# -------------------------------
# 4. 构建验证集 Dataset
# -------------------------------
class MaskedFaceDetectionDataset(torch.utils.data.Dataset):
    def __init__(self, images_dir, ann_dir, tfm=None, target_size=(640, 640)):
        self.images = sorted([f for f in os.listdir(images_dir) if f.endswith(".png")])
        self.images_dir, self.ann_dir = images_dir, ann_dir
        self.tfm = tfm or transforms.ToTensor()
        self.target_size = target_size

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        fn = self.images[idx]
        img_path = os.path.join(self.images_dir, fn)
        xml_path = os.path.join(self.ann_dir, fn.replace(".png", ".xml"))
        img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        labels = []
        if os.path.exists(xml_path):
            root = ET.parse(xml_path).getroot()
            for obj in root.findall('object'):
                name = obj.find('name').text
                if name in CLS2ID:
                    labels.append(CLS2ID[name])
        img = cv2.resize(img, self.target_size)
        img = self.tfm(img)
        target = {"labels": torch.tensor(labels, dtype=torch.int64), "filename": fn}
        return img, target

# -------------------------------
# 5. count_masks() 实现
# -------------------------------
def count_masks(dataset, weights_path=f"{OUTPUT_DIR}/weights_counting.pt",
                imgsz=640, conf=0.25, iou=0.7):
    print("开始推理并统计...")
    model = YOLO(weights_path)
    true_list, pred_list, files = [], [], []
    for img, target in dataset:
        if isinstance(img, torch.Tensor):
            img_np = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        else:
            img_np = img
        res = model.predict(img_np, imgsz=imgsz, conf=conf, iou=iou, verbose=False)
        boxes = res[0].boxes
        if boxes is not None and boxes.cls.numel() > 0:
            pred_cls = boxes.cls.detach().cpu().numpy().astype(int)
        else:
            pred_cls = np.array([], dtype=int)
        P = np.bincount(pred_cls, minlength=3)[:3]
        y = target["labels"].cpu().numpy() if isinstance(target["labels"], torch.Tensor) else np.array(target["labels"])
        T = np.bincount(y, minlength=3)[:3]
        pred_list.append(P)
        true_list.append(T)
        files.append(target.get("filename", ""))

    T_arr = np.stack(true_list, axis=0).astype(np.int64)
    P_arr = np.stack(pred_list, axis=0).astype(np.int64)
    denom = np.maximum(T_arr, 1)
    mape_per_img = np.mean(np.abs(T_arr - P_arr) / denom, axis=1)
    mape = float(np.mean(mape_per_img) * 100.0)

    np.savez(f"{OUTPUT_DIR}/Q6_output.npz",
             true_counts=T_arr, pred_counts=P_arr, mape=mape, filenames=np.array(files))
    print(f"MAPE: {mape:.2f}% (结果已保存到 data/Q6_output.npz)")
    return P_arr, mape

# -------------------------------
# 6. 主流程
# -------------------------------
def main():
    unzip_dataset()
    prepare_yolo_data()
    train_yolo()
    val_data = MaskedFaceDetectionDataset(f"{DATA_DIR}/val", f"{DATA_DIR}/val")
    pred_counts, mape = count_masks(val_data)
    print("预测计数矩阵形状:", pred_counts.shape)

if __name__ == "__main__":
    main()
