from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO("yolo26m.pt")

    model.train(
        data=r"C:\Users\sprin\OneDrive\Bulme\5CHEL\KI\YOLO\BelaKarte.v15-original.yolo26\data.yaml",
        epochs=50,
        imgsz=416,        # 416 statt 640 px (halbiert die Rechenzeit pro Epoche)
        batch=8,          # kleinere Batches für die CPU
        workers=4,        # 4 CPU-Kerne nutzen
        device=0
    )