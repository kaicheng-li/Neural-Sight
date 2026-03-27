import cv2
import numpy as np
import time
import logging
import torch
from typing import Dict, Any, Optional
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision as mp_vision
from transformers import pipeline, CLIPProcessor, CLIPModel, AutoProcessor, AutoModelForZeroShotObjectDetection
import os
from ultralytics import YOLOWorld, SAM # 引入 SAM
from PIL import Image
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
                
                #详细手势判定日志
                if hand_res.gestures and len(hand_res.gestures[0]) > 0:
                    top_gesture = hand_res.gestures[0][0]
                    gesture_name = top_gesture.category_name
                    confidence = top_gesture.score
                    vision_result["hand_gesture"] = gesture_name
                    # 关键日志：查看系统识别出的分类名和它的确信程度
                    logging.info(f"[Vision] 手势识别结果: 【{gesture_name}】, 置信度: {confidence:.2f}")
                else:
                    vision_result["hand_gesture"] = "None"
                    logging.warning("[Vision] 检测到了手，但模型无法匹配任何已知手势 (Top Gesture 为空)")
                    
            else:
                logging.info("[Vision] 视野内未检测到手 (Hand Landmarks 为空)")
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


class AdvancedVisionEngine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logging.info(f"正在加载大模型到 {self.device}，这可能需要一点时间...")

        # 1. 深度估计 (解决前后不分)
        self.depth_pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=0 if self.device=="cuda" else -1)

        # 2. 开放词汇检测器 (替代 YOLO，对长尾和精细物体更好)
        self.detector_processor = AutoProcessor.from_pretrained("google/owlv2-base-patch16-ensemble")
        self.detector_model = AutoModelForZeroShotObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").to(self.device)

        # 3. CLIP 语义校验 (解决名实不符)
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)

        # 4. MediaPipe 手部追踪 (仅用来拿坐标，废弃其手势分类)
        base_options = python.BaseOptions(model_asset_path='gesture_recognizer.task')
        options = mp_vision.GestureRecognizerOptions(base_options=base_options, num_hands=1, running_mode=mp_vision.RunningMode.IMAGE)
        self.hand_tracker = mp_vision.GestureRecognizer.create_from_options(options)

        # 状态缓存 (降低算力消耗)
        self.current_target_text = None
        self.cached_box = None
        self.is_verified = False

    def verify_semantics(self, image: Image.Image, text: str) -> float:
        """使用 CLIP 计算裁剪出的物体与用户描述的匹配度"""
        inputs = self.clip_processor(text=[text], images=image, return_tensors="pt", padding=True).to(self.device)
        outputs = self.clip_model(**inputs)
        logits_per_image = outputs.logits_per_image
        return logits_per_image.item() # 返回匹配得分

    def process_frame(self, frame: np.ndarray, target_text: Optional[str], target_desc: Optional[str]) -> Dict[str, Any]:
        h, w = frame.shape[:2]
        result = {"height": h, "width": w, "target_info": None, "hand_center": None, "hand_depth": None, "target_depth": None, "verified": self.is_verified}

        if not target_text:
            self.cached_box = None
            self.is_verified = False
            return result

        if target_text != self.current_target_text:
            self.current_target_text = target_text
            self.cached_box = None
            self.is_verified = False

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)

        # --- A. 获取全图深度信息 ---
        depth_output = self.depth_pipe(pil_img)
        depth_map = np.array(depth_output["depth"]) # 归一化的深度图矩阵

        # --- B. 目标检测与校验 (缓存机制降低频率) ---
        if self.cached_box is None:
            # 运行 Owlv2 进行开放词汇检测
            inputs = self.detector_processor(text=[[target_text]], images=pil_img, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.detector_model(**inputs)
            target_sizes = torch.tensor([pil_img.size[::-1]])
            # 使用 traceback 提示的 grounded_object_detection 方法
            results = self.detector_processor.post_process_grounded_object_detection(
                outputs, 
                threshold=0.1, 
                target_sizes=target_sizes
            )[0]
            if len(results["boxes"]) > 0:
                # 取置信度最高的框
                best_idx = results["scores"].argmax()
                box = results["boxes"][best_idx].tolist()
                
                # CLIP 二次校验 (截取图片)
                crop_img = pil_img.crop((box[0], box[1], box[2], box[3]))
                score = self.verify_semantics(crop_img, target_desc) # 使用完整的中文描述进行校验
                
                if score > 20.0: # CLIP 得分阈值，需根据实际调试
                    self.cached_box = box
                    self.is_verified = True
                else:
                    logging.warning(f"[Vision] 找到疑似 {target_text}，但特征校验未通过 (得分: {score:.2f})")
                    self.is_verified = False
        
        # 写入目标信息
        if self.cached_box:
            cx, cy = (self.cached_box[0]+self.cached_box[2])/2, (self.cached_box[1]+self.cached_box[3])/2
            # 获取目标区域的平均深度
            ymin, ymax = max(0, int(self.cached_box[1])), min(h, int(self.cached_box[3]))
            xmin, xmax = max(0, int(self.cached_box[0])), min(w, int(self.cached_box[2]))
            t_depth = np.median(depth_map[ymin:ymax, xmin:xmax])

            result["target_info"] = {"center": (cx, cy), "bbox": self.cached_box}
            result["target_depth"] = float(t_depth)

        # --- C. 手部 3D 追踪 ---
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))
        hand_res = self.hand_tracker.recognize(mp_image)
        if hand_res and hand_res.hand_landmarks:
            lms = hand_res.hand_landmarks[0]
            hx = sum(lm.x for lm in lms) / 21 * w
            hy = sum(lm.y for lm in lms) / 21 * h
            result["hand_center"] = {"x": int(hx), "y": int(hy)}
            
            # 获取手掌中心的深度
            safe_y, safe_x = min(int(hy), h-1), min(int(hx), w-1)
            result["hand_depth"] = float(depth_map[safe_y, safe_x])

        return result

class UltimateVisionEngine:
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # 1. YOLO-World (初筛)
        self.yolo_model = YOLOWorld('yolov8s-worldv2.pt')
        
        # 2. MobileSAM (像素分割 - 解决精细物体外形问题)
        # MobileSAM 比原版 SAM 快很多，适合实时
        self.sam_model = SAM('mobile_sam.pt').to(self.device)
        
        # 3. CLIP (语义校验)
        self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
        self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        
        # 4. Depth Anything V2 (3D 深度)
        self.depth_pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=0 if self.device=="cuda" else -1)
        
        # 5. MediaPipe 手部追踪
        base_options = python.BaseOptions(model_asset_path='gesture_recognizer.task')
        options = mp_vision.GestureRecognizerOptions(
            base_options=base_options, num_hands=1, running_mode=mp_vision.RunningMode.IMAGE,min_hand_detection_confidence=0.3, # 从 0.5 降到 0.3
            min_hand_presence_confidence=0.3
        )
        self.hand_tracker = mp_vision.GestureRecognizer.create_from_options(options)

    def process_frame(self, frame, target_text, target_desc):
        h, w = frame.shape[:2]
        result = {"target_info": None, "hand_info": None, "depth_map": None,"width": w, "height": h}
        
        # --- Step A: 深度估计 ---
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_frame)
        depth_map = np.array(self.depth_pipe(pil_img)["depth"])
        result["depth_map"] = depth_map

        # --- Step B: 级联识别 (YOLO -> SAM -> CLIP) ---
        if target_text:
            yolo_results = self.yolo_model.predict(frame, conf=0.1, verbose=False)
            
            best_score = -1
            best_target_info = None
            num_boxes = len(yolo_results[0].boxes) if yolo_results[0].boxes else 0
            logging.info(f"[DEBUG] YOLO 环节: 目标 '{target_text}', 检出框数量: {num_boxes}")
            
            if yolo_results[0].boxes:
                # 选 YOLO 最高的候选
                for box_idx, box_obj in enumerate(yolo_results[0].boxes):
                    box = box_obj.xyxy[0].cpu().numpy()
                
                # 利用 SAM 进行精细分割
                    sam_results = self.sam_model.predict(frame, bboxes=[box], verbose=False)
                    if not sam_results[0].masks:
                        continue # SAM 没有生成有效 Mask，跳过这个候选框
                    mask = sam_results[0].masks.data[0].cpu().numpy() # 得到 0/1 Mask
                    
                    # 利用 Mask 抠图给 CLIP 校验 (排除背景干扰)
                    mask_3d = np.repeat(mask[:, :, np.newaxis], 3, axis=2)
                    masked_crop = (rgb_frame * mask_3d).astype(np.uint8)
                    # 只截取 Mask 所在区域送入 CLIP
                    y_indices, x_indices = np.where(mask > 0)
                    if len(y_indices) == 0: continue
                    crop = masked_crop[y_indices.min():y_indices.max(), x_indices.min():x_indices.max()]
                    if crop.size == 0: continue
                    # CLIP 校验
                    inputs = self.clip_processor(text=[target_desc], images=Image.fromarray(crop), return_tensors="pt", padding=True).to(self.device)
                    with torch.no_grad():
                        score = self.clip_model(**inputs).logits_per_image.item()
                    logging.info(f"[DEBUG] 候选框 {box_idx} ({target_text}) CLIP 得分: {score:.2f}")
                    
                    # 记录得分最高的那个物体
                    if score > best_score:
                        best_score = score
                        best_target_info = {
                            "mask": mask,
                            "center": (int(np.mean(x_indices)), int(np.mean(y_indices))),
                            "z_depth": np.median(depth_map[mask > 0])
                        }
                if score > 18: # 语义匹配成功
                    result["target_info"] = {
                        "mask": mask,
                        "center": (int(np.mean(x_indices)), int(np.mean(y_indices))),
                        "z_depth": np.median(depth_map[mask > 0])
                    }
                else:
                    logging.warning(f"[DEBUG] 目标被过滤：分数 {score:.2f} 低于阈值 18")
            else:
                logging.warning("[DEBUG] SAM 环节失败：未生成有效的 Mask")

        # --- Step C: 手部几何判定 ---
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))
        hand_res = self.hand_tracker.recognize(mp_image)
        if hand_res and hand_res.hand_landmarks:
            logging.info(f"[DEBUG] 成功检测到手，数量: {len(hand_res.hand_landmarks)}")
            lms = hand_res.hand_landmarks[0]
            # 获取指尖和手心
            hx, hy = int(lms[9].x * w), int(lms[9].y * h)
            pinch_dist = ((lms[4].x - lms[8].x)**2 + (lms[4].y - lms[8].y)**2)**0.5
            
            # 判定手心是否落在 SAM 的 Mask 像素上 (像素级接触判定)
            on_mask = False
            if result["target_info"] is not None:
                target_mask = result["target_info"]["mask"]
                if target_mask[min(hy, h-1), min(hx, w-1)] > 0:
                    on_mask = True

            result["hand_info"] = {
                "center": (hx, hy),
                "z_depth": depth_map[min(hy, h-1), min(hx, w-1)],
                "pinch_dist": pinch_dist,
                "is_touching": on_mask
            }
        else:
        # 这一行很重要，能告诉你为什么识别不到
            logging.warning("[DEBUG] 手部检测器未发现有效手势。请确保手掌正对摄像头。")
        
        return {
            "target_info": result["target_info"], # 包含 mask, center, z_depth
            "hand_info": result["hand_info"],     # 包含 center, z_depth, is_touching
            "depth_map": result["depth_map"],       # 整张深度图
            "width": int(w),
            "height": int(h)}

VISION=UltimateVisionEngine() # 替换为更强大的视觉引擎
#VISION = AdvancedVisionEngine()
# Singleton
#VISION = VisionEngine()

