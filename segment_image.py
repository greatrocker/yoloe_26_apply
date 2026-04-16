import cv2
import ctypes
from ultralytics import YOLO

ctypes.windll.shcore.SetProcessDpiAwareness(2)

# ===== 設定區 =====
IMAGE_PATH = "frame_04608.jpg"
MODEL_SIZE = "yoloe-26s-seg.pt"
CLASSES = ["brown pcb", "glove"]
CONFIDENCE = 0.5
# ==================

# 載入模型 & 設定文字提示
model = YOLO(MODEL_SIZE)
model.set_classes(CLASSES, model.get_text_pe(CLASSES))

# 推論
results = model.predict(IMAGE_PATH, conf=CONFIDENCE)

# 印出偵測結果
result = results[0]
if result.boxes is not None and len(result.boxes):
    for i in range(len(result.boxes)):
        cls_id = int(result.boxes.cls[i])
        conf = float(result.boxes.conf[i])
        class_name = result.names[cls_id]
        x1, y1, x2, y2 = result.boxes.xyxy[i].tolist()
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        print(f"{class_name} 信心={conf:.2f} "
              f"BBox=({x1:.0f},{y1:.0f})-({x2:.0f},{y2:.0f}) "
              f"中心=({cx:.0f},{cy:.0f})")
        if result.masks is not None:
            mask_poly = result.masks.xy[i]
            print(f"  遮罩頂點數: {len(mask_poly)}")
else:
    print("未偵測到任何物件")

# 顯示標註圖片（自動縮放至螢幕大小）
annotated = results[0].plot()
user32 = ctypes.windll.user32
screen_w, screen_h = user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
img_h, img_w = annotated.shape[:2]
scale = min(screen_w / img_w, screen_h / img_h) * 0.9
annotated = cv2.resize(annotated, (int(img_w * scale), int(img_h * scale)))
cv2.imshow("YOLOe26-seg Segmentation", annotated)
cv2.waitKey(0)
cv2.destroyAllWindows()
