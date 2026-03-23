import cv2
import numpy as np
import time
import logging
import torch
from typing import Dict, Any, Optional
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# --- PYTORCH 2.6 COMPATIBILITY PATCH (CRITICAL) ---
_orig_load = torch.load
def _hooked_load(*args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _orig_load(*args, **kwargs)
torch.load = _hooked_load

from ultralytics import YOLO
# --------------------------------------------------

# --- INDUSTRY STANDARD VIDEO PIPELINE PATCH ---
# Use the official MediaPipe LIVE_STREAM mode for low-latency, hallucination-free tracking.
class VisionEngine:
    def __init__(self, yolo_model_path='yolov8s-seg.pt'):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.yolo_model = YOLO(yolo_model_path)
        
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
        now = time.time()
        h, w = frame.shape[:2]
        vision_result = {"height": h, "width": w, "target_info": None, "hand_center": None, "hand_gesture": "None"}
        
        if not target_text or target_text == "None": return vision_result

        # ── Step A: Professional Tracking Framework (YOLO Predict) ────────────
        # Using a higher iou and standard confidence for "anchored" detection
        results = self.yolo_model.predict(frame, verbose=False, conf=0.15, iou=0.45,retina_masks=True)
        logging.info(f"[Vision] YOLO 推理完成，检测到 {len(results[0].boxes) if results and results[0].boxes else 0} 个目标")
        current_hit = None
        if results and results[0].boxes:
            masks = results[0].masks  # 新增
            detected_labels = [self.yolo_model.names[int(b.cls[0])] for b in results[0].boxes]
            logging.info(f"[Vision] YOLO 识别到以下物体: {detected_labels}")
            for i,box in enumerate(results[0].boxes):
                label = self.yolo_model.names[int(box.cls[0])]
                if target_text.lower() in label.lower() or label.lower() in target_text.lower():
                    xyxy = box.xyxy[0].cpu().numpy()
                    current_hit = {
                        "center": (float((xyxy[0]+xyxy[2])/2), float((xyxy[1]+xyxy[3])/2)),
                        "bbox": xyxy.tolist(),
                        "area": float(np.sum(masks.data[i].cpu().numpy())) / (h * w) if masks is not None else 0.0,
                        "label": label,
                        "mask": masks.data[i].cpu().numpy() if masks is not None else None  # 可选：传递mask给前端或后续分析
                    }
                    break

        # ── Step B: Temporal Consistency (Anti-Hallucination) ────────────────
        if current_hit:
            self._last_target = current_hit
            self._target_timer = now
            logging.info(f"[Vision] 命中目标: {current_hit['label']}, 匹配: {target_text}")
        elif self._last_target and (now - self._target_timer < self._target_ttl):
            # Framework "Coasting": Use memory to keep navigation active
            current_hit = self._last_target
            logging.info("[Vision] 未检测到目标或未匹配目标")
            
        vision_result["target_info"] = current_hit

        # ── Step C: Hand Context (Gesture System - Memory Aligned) ───────────
        max_dim = max(h, w)
        pad_h, pad_w = (max_dim-h)//2, (max_dim-w)//2
        square_frame = cv2.copyMakeBorder(frame, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT, value=[0,0,0])
        
        # MEMORY ALIGNMENT: CRITICAL for preventing KERNELBASE.dll crashes in MediaPipe native C++
        rgb_data = cv2.cvtColor(square_frame, cv2.COLOR_BGR2RGB)
        aligned_data = np.ascontiguousarray(rgb_data)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=aligned_data)
        
        try:
            hand_res = self.recognizer.recognize(mp_image)
            if hand_res and hand_res.hand_landmarks:
                lms = hand_res.hand_landmarks[0]
                # Weighted average for stability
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
            # ── Step D: 判定手中心是否在目标mask内 ─────────────
        hand_on_target = False
        if current_hit and current_hit.get("mask") is not None and vision_result.get("hand_center"):
            mask = current_hit["mask"]
            hx, hy = int(vision_result["hand_center"]["x"]), int(vision_result["hand_center"]["y"])
            # 边界保护
            if 0 <= hy < mask.shape[0] and 0 <= hx < mask.shape[1]:
                hand_on_target = bool(mask[hy, hx] > 0.5)
        vision_result["hand_on_target"] = hand_on_target
        
        logging.debug(f"YOLO target: {current_hit}, Hand gesture: {vision_result['hand_gesture']}")
        logging.info(f"[Vision] hand_on_target: {vision_result['hand_on_target']}")
        return vision_result

# Singleton
VISION = VisionEngine()
