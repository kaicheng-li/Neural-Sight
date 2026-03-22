import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import re
import time
import threading
import logging
from typing import List, Dict, Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from transformers import pipeline, MarianMTModel, MarianTokenizer

from vision import VisionEngine
from guidance import GuidanceManager

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ─── Models ───────────────────────────────────────────────────────────────────
MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "yolov8n.pt")

print("Loading AI Intent Engine (mDeBERTa-v3 multilingual)...")
INTENT_MODEL = "moritzlaurer/mDeBERTa-v3-base-mnli-xnli"
INTENT_CLASSIFIER = pipeline("zero-shot-classification", model=INTENT_MODEL, device=-1)

# Translation model — lazy-loaded on first Chinese query (avoids slow startup)
_MT_MODEL_NAME = "Helsinki-NLP/opus-mt-zh-en"
_MT_TOKENIZER: Optional[Any] = None
_MT_MODEL:     Optional[Any] = None
_MT_LOCK = threading.Lock()

VISION   = VisionEngine(yolo_model_path=MODEL_PATH)
GUIDANCE = GuidanceManager(use_chinese=True)

# ─── Noun extraction helper ────────────────────────────────────────────────────
_SEARCH_VERBS_ZH = re.compile(
    r"(帮我|请帮我|请|能帮我|帮|我想|我要|我需要)?"
    r"(找|寻找|搜索|查找|看看|在哪|定位|帮我找|找一下|找找)?"
    r"(一下|一个|我的)?"
)
_FILLER_ZH = re.compile(r"[，。！？、\s]+")
_HAS_CJK   = re.compile(r"[\u4e00-\u9fff]")


def extract_target(text: str) -> str:
    """
    Strips search-intent verbs and filler words, returning the bare noun.
    E.g. '帮我找一下我的杯子' -> '杯子'
         'find my phone please' -> 'phone'
    """
    t = text.strip()
    en_match = re.search(
        r"(?:find|look for|search for|where(?:'s| is)|locate|get me|bring me)\s+(?:my\s+|the\s+|a\s+)?(.+)",
        t, re.IGNORECASE
    )
    if en_match:
        return en_match.group(1).strip().rstrip(".!?,").strip()

    t_clean = _SEARCH_VERBS_ZH.sub("", t)
    t_clean = _FILLER_ZH.sub("", t_clean).strip()
    return t_clean if t_clean else t


def translate_to_en(text: str) -> str:
    """
    Translate any text to English using MarianMT (lazy-loaded on first call).
    If the text is already English (no CJK characters), return as-is.
    """
    global _MT_MODEL, _MT_TOKENIZER
    if not _HAS_CJK.search(text):
        return text
    with _MT_LOCK:
        if _MT_MODEL is None:
            logging.info(f"[TRANSLATE] Loading {_MT_MODEL_NAME} on first use...")
            _MT_TOKENIZER = MarianTokenizer.from_pretrained(_MT_MODEL_NAME)
            _MT_MODEL     = MarianMTModel.from_pretrained(_MT_MODEL_NAME)
            logging.info("[TRANSLATE] Model ready.")
    try:
        inputs     = _MT_TOKENIZER([text], return_tensors="pt", padding=True)
        translated = _MT_MODEL.generate(**inputs)
        result     = _MT_TOKENIZER.decode(translated[0], skip_special_tokens=True)
        return result.lower().strip()
    except Exception as e:
        logging.warning(f"[TRANSLATE] Failed: {e}, falling back to original")
        return text


# ─── App State ────────────────────────────────────────────────────────────────
class AppState:
    def __init__(self):
        self.lock = threading.Lock()
        self.target_label: Optional[str] = None    # English, for vision engine
        self.target_display: Optional[str] = None  # Original language, for speech
        self.target_selected: bool = False
        self.current_instruction: str = ""
        self.last_infer_ms: float = 0.0

state = AppState()

# ─── FastAPI ──────────────────────────────────────────────────────────────────
app = FastAPI(title="Neural Sight", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

# ─── Routes ───────────────────────────────────────────────────────────────────

@app.post("/api/think")
def ai_think(body: Dict[str, str] = Body(...)):
    """
    Multilingual AI intent brain.
    Classifies intent, extracts target noun, translates to English for vision.
    """
    text = body.get("text", "").strip()
    if not text:
        return {"status": "ignored"}

    candidate_labels = [
        "search for a specific object or item",
        "stop searching or cancel the current task",
        "change the spoken language to English or Chinese",
        "memorize or learn a new personal item",
        "casual conversation or greeting",
    ]
    result = INTENT_CLASSIFIER(text, candidate_labels)
    intent = result["labels"][0]
    score  = result["scores"][0]
    next_s = result["scores"][1] if len(result["scores"]) > 1 else 0.0

    logging.info(f"[THINK] '{text}' → '{intent}' ({score:.2f})")

    is_confident = score > 0.42 or (score > 0.28 and score / (next_s + 1e-9) > 2.0)
    if not is_confident:
        return {"status": "uncertain"}

    # ── Stop / Cancel ─────────────────────────────────────────────────────────
    if intent == "stop searching or cancel the current task":
        with state.lock:
            state.target_label = None
            state.target_display = None
            state.target_selected = False
        GUIDANCE.reset()
        fb = "好的，已停止搜寻。" if GUIDANCE.use_chinese else "Stopped. What else can I help with?"
        return {"status": "stopped", "feedback": fb}

    # ── Language Switch ────────────────────────────────────────────────────────
    if intent == "change the spoken language to English or Chinese":
        if score < 0.60:
            return {"status": "uncertain"}
        want_en = any(w in text.lower() for w in ["english", "英文", "英语"])
        want_zh = any(w in text for w in ["中文", "普通话", "汉语"])
        if want_en:
            new_zh = False
        elif want_zh:
            new_zh = True
        else:
            new_zh = not GUIDANCE.use_chinese
        if new_zh == GUIDANCE.use_chinese:
            return {"status": "ignored"}
        GUIDANCE.use_chinese = new_zh
        fb = "已切换到中文。" if new_zh else "Switched to English."
        return {"status": "config_change", "lang": "zh" if new_zh else "en", "feedback": fb}

    # ── Learn a new item ──────────────────────────────────────────────────────
    if intent == "memorize or learn a new personal item":
        fb = "好的，请把物体放在镜头中央，3 秒后我将记录它。" if GUIDANCE.use_chinese \
             else "Place the item in front of the camera. I'll memorize it in 3 seconds."
        return {"status": "learning_mode", "label": text, "feedback": fb}

    # ── Search (primary intent) ───────────────────────────────────────────────
    if intent == "search for a specific object or item":
        target_display = extract_target(text)        # Original language (for speech)
        target_en      = translate_to_en(target_display)  # English (for YOLO/CLIP)
        with state.lock:
            state.target_label   = target_en       # Vision engine always gets English
            state.target_display = target_display
            state.target_selected = True
        GUIDANCE.reset()
        fb = f"好的，正在为您寻找：{target_display}" if GUIDANCE.use_chinese else f"Searching for {target_display}."
        return {"status": "searching", "target": target_display, "feedback": fb}

    return {"status": "ignored"}


@app.post("/api/learn")
async def learn_item(file: UploadFile = File(...), label: str = Body(...)):
    content  = await file.read()
    np_arr   = np.frombuffer(content, np.uint8)
    frame    = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image")
    target_display = extract_target(label)
    target_en      = translate_to_en(target_display)
    success  = VISION.learn_item(frame, target_en)
    if success:
        with state.lock:
            state.target_label   = target_en
            state.target_display = target_display
            state.target_selected = True
        GUIDANCE.reset()
        msg = f'已记住"{target_display}"，现在开始为您定位。' if GUIDANCE.use_chinese \
              else f'Memorized "{target_display}". Now searching for it.'
        return {"status": "success", "message": msg}
    return {"status": "error", "message": "Unable to capture item features."}


@app.post("/api/infer")
async def infer(file: UploadFile = File(...)):
    current_target = state.target_label   # English label for vision

    content = await file.read()
    np_arr  = np.frombuffer(content, np.uint8)
    frame   = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image")

    t0 = time.time()
    vision_result = VISION.process_frame(frame, target_text=current_target)

    display_target = state.target_display or current_target
    if current_target:
        instruction, phase = GUIDANCE.generate_guidance(vision_result, display_target)
    else:
        instruction = ""
        phase = "idle"

    with state.lock:
        state.current_instruction = instruction
        state.last_infer_ms = (time.time() - t0) * 1000

    target_info = vision_result["target_info"]
    
    # Inherit robust occlusion-proof memory from GUIDANCE
    if current_target and getattr(GUIDANCE, "last_target_info", None) and GUIDANCE.phase not in ["searching", "idle"]:
        target_info = GUIDANCE.last_target_info

    hand_center = vision_result["hand_center"]
    if not hand_center and getattr(GUIDANCE, "last_hand_center", None) and GUIDANCE.phase == "guiding":
        hand_center = GUIDANCE.last_hand_center
    
    # Provide exactly one bounding box (the targeted object) instead of confusing the UI
    detections_to_draw = [target_info] if target_info else []

    # Calculate PROXIMITY (0.0=far, 1.0=touching) for the frontend radar and haptic vibration
    dist_ratio = 0.0
    if target_info and hand_center:
        w, h = vision_result["width"], vision_result["height"]
        tx, ty = target_info["center"][0] / w, target_info["center"][1] / h
        hx, hy = hand_center["x"] / w, hand_center["y"] / h
        dist = ((tx - hx)**2 + (ty - hy)**2)**0.5
        dist_ratio = float(max(0.0, 1.0 - (dist * 2.0)))
    elif target_info:
        dist_ratio = float(target_info.get("area", 0.0))

    return {
        "instruction":     instruction,
        "phase":           phase,
        "width":           vision_result["width"],
        "height":          vision_result["height"],
        "detections":      detections_to_draw,
        "hand_center":     hand_center,
        "target_detected": target_info is not None,
        "hand_detected":   hand_center is not None,
        "distance_ratio":  dist_ratio,
        "infer_ms":        round(state.last_infer_ms, 2),
    }


@app.get("/api/status")
def get_status():
    with state.lock:
        return {
            "status":        "active",
            "target":        state.target_display if state.target_selected else None,
            "instruction":   state.current_instruction,
            "last_infer_ms": state.last_infer_ms,
        }


@app.get("/")
def serve_index():
    return FileResponse("../frontend/index.html")

app.mount("/static", StaticFiles(directory="../frontend/static"), name="static")


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    logging.info("═" * 45)
    logging.info("  Neural Sight v3.0 — Production Ready")
    logging.info(f"  Vision Device : {VISION.device}")
    logging.info(f"  Intent Model  : {INTENT_MODEL}")
    logging.info(f"  Translation   : {_MT_MODEL_NAME}")
    logging.info("═" * 45)
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)