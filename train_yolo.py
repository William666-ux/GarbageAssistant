from ultralytics import YOLO
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "GarbageImageDataset/dataset/data.yaml"
PROJECT_DIR = ROOT / "utils/yolo_runs"


def main():
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"找不到 data.yaml：{DATA_YAML}")

    model = YOLO("yolov8m.pt")

    model.train(
        data=str(DATA_YAML),
        epochs=200,
        imgsz=640,
        batch=16,
        project=str(PROJECT_DIR),
        name="garbage_yolov8m",
        patience=40,
        pretrained=True
    )

    print("训练完成！")
    print("模型保存位置：")
    print(model.trainer.best)


if __name__ == "__main__":
    main()
