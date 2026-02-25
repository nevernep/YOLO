from ultralytics import YOLO

model = YOLO("yolo11n.pt")

results = model("trainTest/07.jpg")
results[0].show()