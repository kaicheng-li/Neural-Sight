import os
import cv2
import torch
import numpy as np
import mediapipe as mp
from PIL import Image
from typing import List, Dict, Any, Optional
from transformers import CLIPProcessor, CLIPModel
from ultralytics import YOLO
from contextlib import contextmanager

class VisionEngine:
    def __init__(self, yolo_model_path: str = "yolov8n.pt", clip_model_name: str = "openai/clip-vit-base-patch32"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.frame_count = 0  # For sparse CLIP sampling
        self.last_target_info: Optional[Dict[str, Any]] = None
        self.last_target_ttl = 0  # Number of frames to persist the last target
        self.last_target_track_id: Optional[int] = None

        # Load YOLO
        with self._temporary_torch_load_patch():
            self.yolo_model = YOLO(yolo_model_path)

        # Load CLIP
        self.clip_model = CLIPModel.from_pretrained(clip_model_name).to(self.device)
        self.clip_processor = CLIPProcessor.from_pretrained(clip_model_name)

        # Load Mediapipe Hands
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.35, # Aggressively lower for motion blur
            min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.35
        )
        self.hand_landmarker = vision.HandLandmarker.create_from_options(options)

        # Personalization Vault (Few-shot learning)
        self.vault_path = "vault.json"
        self.personal_vault: Dict[str, List[float]] = self._load_vault()

    def _load_vault(self) -> Dict[str, List[float]]:
        if os.path.exists(self.vault_path):
            import json
            try:
                with open(self.vault_path, 'r') as f:
                    return json.load(f)
            except:
                return {}
        return {}

    def _save_vault(self):
        import json
        with open(self.vault_path, 'w') as f:
            json.dump(self.personal_vault, f)

    def learn_item(self, frame: np.ndarray, label: str) -> bool:
        """Extract CLIP embedding of the central item and save it."""
        h, w, _ = frame.shape
        cx, cy = w // 2, h // 2
        dw, dh = w // 4, h // 4
        crop = frame[cy-dh:cy+dh, cx-dw:cx+dw]
        if crop.size == 0: return False
        img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        with torch.no_grad():
            inputs = self.clip_processor(images=img, return_tensors="pt").to(self.device)
            features = self.clip_model.get_image_features(**inputs)
            features = (features / features.norm(p=2, dim=-1, keepdim=True)).cpu().numpy().flatten().tolist()
        self.personal_vault[label.lower()] = features
        self._save_vault()
        return True

    @contextmanager
    def _temporary_torch_load_patch(self):
        original_load = torch.load
        def _patched_torch_load(*args, **kwargs):
            kwargs.setdefault("weights_only", False)
            return original_load(*args, **kwargs)
        torch.load = _patched_torch_load
        try:
            yield
        finally:
            torch.load = original_load

    def process_frame(self, frame: np.ndarray, target_text: Optional[str] = None) -> Dict[str, Any]:
        """
        CPU-Optimized Tiered Inference:
        1. YOLO (fast, every frame) -> exact label match
        2. CLIP Grid Scan (slow, every 3rd frame) -> semantic match
        3. Personal Vault (slow, every 3rd frame, only if needed)
        """
        self.frame_count += 1
        h, w, _ = frame.shape

        # Initialize result
        vision_result: Dict[str, Any] = {
            "width": w, "height": h,
            "detections": [], "target_info": None, "hand_center": None
        }

        # ── Tier 1: YOLO Detection (fast, every frame) ────────────────────────
        yolo_results = self.yolo_model(frame, verbose=False, conf=0.25)[0]
        yolo_detections = []
        for box in yolo_results.boxes:
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].cpu().numpy()]
            label = self.yolo_model.names[int(box.cls[0])]
            conf = float(box.conf[0])
            track_id = int(box.id[0]) if box.id is not None else None
            yolo_detections.append({
                "label": label, "confidence": conf,
                "bbox": [x1, y1, x2, y2],
                "center": [(x1+x2)/2, (y1+y2)/2],
                "area_ratio": (x2-x1)*(y2-y1)/(h*w),
                "track_id": track_id
            })
        vision_result["detections"] = yolo_detections

        # ── Target Search ──────────────────────────────────────────────────────
        target_info = None
        if target_text:
            # Step A.1: Absolute Temporal Track-ID Match (Fastest, zero NLP)
            if self.last_target_track_id is not None:
                for d in yolo_detections:
                    if d["track_id"] == self.last_target_track_id:
                        target_info = {
                            "center": d["center"], "bbox": d["bbox"],
                            "area": d["area_ratio"], "conf": d["confidence"],
                            "label": target_text  # Inherit semantic label
                        }
                        break
                        
            # Step A.2: YOLO fuzzy label match (if track ID lost or not yet acquired)
            if not target_info:
                import string
                clean_t = target_text.lower().translate(str.maketrans('','', string.punctuation)).replace('s', '')
                candidates = []
                for d in yolo_detections:
                    clean_l = d["label"].lower().replace('s', '')
                    if clean_t in clean_l or clean_l in clean_t:
                        candidates.append(d)
                
                if candidates:
                    if self.last_target_info:
                        px, py = self.last_target_info["center"]
                        candidates.sort(key=lambda d: (d["center"][0] - px)**2 + (d["center"][1] - py)**2)
                    else:
                        candidates.sort(key=lambda d: d["area_ratio"], reverse=True)
                    
                    c = candidates[0]
                    target_info = {
                        "center": c["center"], "bbox": c["bbox"],
                        "area": c["area_ratio"], "conf": c["confidence"],
                        "label": c["label"]
                    }
                    self.last_target_track_id = c["track_id"]

            # Step B/C: Deep Semantic Scan — Evaluate YOLO proposals with CLIP/Vault
            if not target_info and self.frame_count % 3 == 0 and yolo_detections:
                search_crops = []
                search_meta = []
                for d in yolo_detections:
                    x1, y1, x2, y2 = map(int, d["bbox"])
                    crop = frame[max(0, int(y1)):min(h, int(y2)), max(0, int(x1)):min(w, int(x2))]
                    if crop.size > 0:
                        search_crops.append(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
                        search_meta.append({
                            "bbox": d["bbox"], "center": d["center"], 
                            "area_ratio": d["area_ratio"], "track_id": d["track_id"]
                        })

                if search_crops:
                    with torch.no_grad():
                        # ADD NEGATIVE PROMPT to calibrate probability! Correct sum to 1.0 logic.
                        prompts = [f"a photo of {target_text}", "a photo of an empty space, background, wall, floor, or irrelevant generic objects"]
                        inputs = self.clip_processor(
                            text=prompts,
                            images=search_crops, return_tensors="pt", padding=True
                        ).to(self.device)
                        outputs = self.clip_model(**inputs)
                        
                        # logits_per_image is [num_crops, 2]. 
                        # softmax(dim=1) gets true confidence of target vs background for EACH crop independent of the others.
                        probs = outputs.logits_per_image.softmax(dim=1)[:, 0].cpu().numpy().flatten()
                        
                    best_idx = int(np.argmax(probs))
                    # Threshold must be strong enough to beat the background conclusively
                    if probs[best_idx] > 0.65:
                        m = search_meta[best_idx]
                        target_info = {
                            "center": m["center"], "bbox": m["bbox"],
                            "area": m["area_ratio"], "conf": float(probs[best_idx]),
                            "label": target_text
                        }
                        self.last_target_track_id = m.get("track_id")

                    # Step C: Personal Vault — cosine similarity (only if CLIP also fails)
                    clean_target = target_text.lower()
                    if not target_info and clean_target in self.personal_vault:
                        vault_vec = torch.tensor(self.personal_vault[clean_target]).to(self.device).unsqueeze(0)
                        with torch.no_grad():
                            img_inp = self.clip_processor(images=search_crops, return_tensors="pt").to(self.device)
                            img_feats = self.clip_model.get_image_features(**img_inp)
                            img_feats = img_feats / img_feats.norm(p=2, dim=-1, keepdim=True)
                            sims = torch.matmul(img_feats, vault_vec.T).cpu().numpy().flatten()
                        best_v = int(np.argmax(sims))
                        if sims[best_v] > 0.80:
                            m = search_meta[best_v]
                            target_info = {
                                "center": m["center"], "bbox": m["bbox"],
                                "area": m["area_ratio"], "conf": float(sims[best_v]),
                                "label": f"Your {target_text}"
                            }

        # ── Target Persistence (Prevents Flickering) ──────────────────────────
        if target_info:
            self.last_target_info = target_info
            # Keep for 4 frames (covers the 3-frame CLIP interval)
            self.last_target_ttl = 4
        elif self.last_target_ttl > 0:
            target_info = self.last_target_info
            self.last_target_ttl -= 1

        vision_result["target_info"] = target_info

        # ── Hand Tracking ──────────────────────────────────────────────────────
        hand_center = None
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        hand_results = self.hand_landmarker.detect(mp_image)
        if hand_results.hand_landmarks:
            lms = hand_results.hand_landmarks[0]
            hand_center = {
                "x": int(sum(lm.x * w for lm in lms) / len(lms)),
                "y": int(sum(lm.y * h for lm in lms) / len(lms))
            }
        vision_result["hand_center"] = hand_center

        return vision_result
