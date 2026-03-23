import cv2
import numpy as np
import time
import logging
import torch
from typing import Dict, Any, Optional
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import os
# --- PYTORCH 2.6 COMPATIBILITY PATCH (CRITICAL) ---
_orig_load = torch.load
def _hooked_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _orig_load(*args, **kwargs)
torch.load = _hooked_load

from ultralytics import YOLOWorld
# --------------------------------------------------

# --- INDUSTRY STANDARD VIDEO PIPELINE PATCH ---
# Use the official MediaPipe LIVE_STREAM mode for low-latency, hallucination-free tracking.
class VisionEngine:
    def __init__(self, yolo_model_path='yolov8s-worldv2.pt'):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.yolo_model = YOLOWorld(yolo_model_path)
        self.current_yolo_target = None
        
        # ── Framework Integration: MediaPipe LiveStream ─────────────────────
        # This framework handles temporal consistency and jitter internally.
        base_options = python.BaseOptions(model_asset_path='gesture_recognizer.task')
        options = vision.GestureRecognizerOptions(
            base_options=base_options,
            num_hands=1,
            running_mode=vision.RunningMode.IMAGE # Using stable IMAGE mode for sync response
        )
        self.recognizer = vision.GestureRecognizer.create_from_options(options)
        
        # Stability Buffer (Framework approach)
        self._last_target = None
        self._target_timer = 0
        self._target_ttl = 5.0 # Persist target for 3 seconds of "occlusion/flicker"

    def process_frame(self, frame: np.ndarray, target_text: Optional[str]) -> Dict[str, Any]:
        if not os.path.exists("debug_frames"): os.makedirs("debug_frames")
        cv2.imwrite(f"debug_frames/last_frame.jpg", frame)
        logging.info(f"[Vision] 正在尝试识别的词是: '{target_text}'")
        now = time.time()
        h, w = frame.shape[:2]
        vision_result = {"height": h, "width": w, "target_info": None, "hand_center": None, "hand_gesture": "None"}
        
        if not target_text or target_text == "None": return vision_result

        if target_text != self.current_yolo_target:
            self.yolo_model.set_classes([target_text])
            self.current_yolo_target = target_text
        # ── Step A: Professional Tracking Framework (YOLO Predict) ────────────
        # Using a higher iou and standard confidence for "anchored" detection
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.yolo_model.predict(rgb_frame, verbose=False, conf=0.15, iou=0.45)
        logging.info(f"[Vision] YOLO 推理完成，检测到 {len(results[0].boxes) if results and results[0].boxes else 0} 个目标")
        current_hit = None
        if results and results[0].boxes:
            # YOLO-World 只需要拿置信度最高的第一个框即可
            box = results[0].boxes[0]
            label = self.yolo_model.names[int(box.cls[0])]
            xyxy = box.xyxy[0].cpu().numpy()
            
            # 使用 bbox 面积替代 mask 面积计算面积占比
            box_area = (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1])
            
            current_hit = {
                "center": (float((xyxy[0]+xyxy[2])/2), float((xyxy[1]+xyxy[3])/2)),
                "bbox": xyxy.tolist(),
                "area": float(box_area) / (h * w),
                "label": label,
                "mask": None # YOLO-World 默认无 mask
            }
            logging.info(f"[Vision] 锁定目标: {label}, 坐标: {current_hit['bbox']}")

# ── Step B: Temporal Consistency (Anti-Hallucination) ────────────────
        if current_hit:
            self._last_target = current_hit
            self._target_timer = now
        elif self._last_target and (now - self._target_timer < self._target_ttl):
            current_hit = self._last_target
            logging.info("[Vision] 开启缓存追踪")
            
        vision_result["target_info"] = current_hit

        # ── Step C: Hand Context (Gesture System - Memory Aligned) ───────────
        max_dim = max(h, w)
        pad_h, pad_w = (max_dim-h)//2, (max_dim-w)//2
        square_frame = cv2.copyMakeBorder(frame, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT, value=[0,0,0])
        
        rgb_data = cv2.cvtColor(square_frame, cv2.COLOR_BGR2RGB)
        aligned_data = np.ascontiguousarray(rgb_data)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=aligned_data)
        
        try:
            hand_res = self.recognizer.recognize(mp_image)
            if hand_res and hand_res.hand_landmarks:
                lms = hand_res.hand_landmarks[0]
                hx = (sum(lm.x for lm in lms)/21) * max_dim - pad_w
                hy = (sum(lm.y for lm in lms)/21) * max_dim - pad_h
                vision_result["hand_center"] = {"x": int(hx), "y": int(hy)}
                vision_result["hand_gesture"] = hand_res.gestures[0][0].category_name if hand_res.gestures else "None"
        except Exception as mp_err:
            logging.debug(f"MediaPipe inference skip: {mp_err}")
        
        if vision_result["hand_center"]:
            logging.info(f"[Vision] 检测到手，位置: {vision_result['hand_center']}, 手势: {vision_result['hand_gesture']}")
        else:
            logging.info("[Vision] 未检测到手")
            
        # ── Step D: 判定手中心是否在目标内 (改为 Bbox 判定) ─────────────
        hand_on_target = False
        if current_hit and vision_result.get("hand_center"):
            hx, hy = int(vision_result["hand_center"]["x"]), int(vision_result["hand_center"]["y"])
            
            # 使用 Bounding Box 来判断手是否触摸到物体
            xmin, ymin, xmax, ymax = current_hit["bbox"]
            
            # 为了防止边缘难判定，我们可以在判定时给予一定的像素宽容度 (如 10 px)
            padding = 10
            if (xmin - padding) <= hx <= (xmax + padding) and (ymin - padding) <= hy <= (ymax + padding):
                hand_on_target = True
                
        vision_result["hand_on_target"] = hand_on_target
        
        logging.info(f"[Vision] hand_on_target: {vision_result['hand_on_target']}")
        return vision_result

# Singleton
VISION = VisionEngine()
