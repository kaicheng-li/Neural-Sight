import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import json
import re
import time
import threading
import logging
from typing import List, Dict, Any, Optional
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException, Body, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
endpoint = "https://models.github.ai/inference"
model = "openai/gpt-4.1"
token = os.environ["GITHUB_TOKEN"]
client = OpenAI(base_url=endpoint,api_key=token,)
from vision import UltimateVisionEngine
from guidance import UltraGuidanceManager

# Standard regex for Chinese character detection in translation logic
_HAS_CJK = re.compile(r"[\u4e00-\u9fff]")

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# ─── Neural Sight Models (Pre-loaded on GPU) ─────────────────────────────────
# User Request: "有啥开源框架全都换掉". Upgrading from YOLOv8n to YOLOv8s architecture.
VISION   = UltimateVisionEngine()
GUIDANCE = UltraGuidanceManager()

# Select GPU if available, otherwise CPU. Force immediate load for ZERO latency.
device_id = 0 if VISION.device == "cuda" else -1
print(f"Pre-warming NLP Brain on {VISION.device}...")

def call_llm_api(user_text: str) -> (str, str):
    """
    用结构化prompt调用大模型API，返回(中文描述, 英文目标)。
    """
    prompt = (
        "你是一个视觉助手，用户会用自然语言告诉你要找什么物体,并描述它们的特征。\n"
        "请你理解后只输出如下JSON，不要输出其它内容：\n"
        "{\n"
        '  "valid": true/false,\n'
        '  "zh": "物体的中文描述",\n'
        '  "en": "物体的英文描述",\n'
        '  "reason": "如不能理解，请简要说明原因，否则留空"\n'
        "}\n"
        f"例如：用户输入：找一个蓝色的瓶子，你的输出：\n"
        "{\n"
        '  "valid": true,\n'
        '  "zh": "蓝色的瓶子",\n'
        '  "en": "blue bottle",\n'
        '  "reason": ""\n'
        "}\n"
        f"用户输入：{user_text}\n"
        "你的输出："
    )
    response = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        temperature=1.0,
        top_p=1.0,
        model=model
    )
    text = response.choices[0].message.content.strip()
    try:
        result = json.loads(text)
        return result
    except Exception as e:
        logging.error(f"[LLM JSON PARSE ERROR] {e} | 原始返回: {text}")
        return {"valid": False, "zh": "", "en": "", "reason": "大模型返回格式错误"}
# ─── Noun extraction helper ────────────────────────────────────────────────────
# Decision results are now driven solely by raw model outputs
def convert_numpy(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_numpy(i) for i in obj]
    else:
        return obj
# App State logic begins...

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
    text = body.get("text", "").strip()
    logging.info(f"[API] /api/think 收到指令: {text}")
    if not text:
        logging.info("[API] /api/think 忽略空指令")
        return {"status": "ignored"}

    # 用 prompt 调用大模型API理解用户意图
    try:
        llm_result = call_llm_api(text)
    except Exception as e:
        logging.error(f"[LLM ERROR] {e}")
        return {"status": "error", "feedback": "理解失败，请重试"}

    if not llm_result.get("valid"):
        reason = llm_result.get("reason", "未能理解您的指令，请再说一次")
        return {"status": "uncertain", "feedback": reason}

    with state.lock:
        state.target_label = llm_result.get("en", "")
        state.target_display = llm_result.get("zh", "")
        state.target_selected = True

    GUIDANCE.force_reset()
    fb = f"好的，正在为您寻找：{llm_result.get('zh', '')}。"
    return {
        "status": "searching",
        "target": llm_result.get("en", ""),
        "feedback": fb
    }

@app.post("/api/learn")
async def learn_item(file: UploadFile = File(...), label: str = Body(...)):
    content  = await file.read()
    np_arr   = np.frombuffer(content, np.uint8)
    frame    = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image")
        # 用大模型理解和标准化label
    llm_result = call_llm_api(label)
    if not llm_result.get("valid"):
        return {"status": "error", "message": llm_result.get("reason", "标签无效")}
    target_zh = llm_result.get("zh", label)
    target_en = llm_result.get("en", label)
    success = VISION.learn_item(frame, target_en)
    if success:
        with state.lock:
            state.target_label   = target_en
            state.target_display = target_zh
            state.target_selected = False # This was True, but should be False after learning, until a search is initiated.
        GUIDANCE.force_reset()
        msg = f'已记住"{target_zh}"，现在开始为您定位。' if GUIDANCE.use_chinese \
              else f'Memorized "{target_zh}". Now searching for it.'
        return {"status": "success", "message": msg}
    return {"status": "error", "message": "Unable to capture item features."}


@app.websocket("/ws/infer")
async def websocket_infer(websocket: WebSocket):
    await websocket.accept()
    logging.info("[WS] WebSocket 连接已建立")
    while True:
        try:
            content = await websocket.receive_bytes()
            logging.info("[WS] 收到新帧，准备推理")
            current_target = state.target_label
            display_target = state.target_display or current_target
            
            np_arr  = np.frombuffer(content, np.uint8)
            frame   = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if frame is None:
                logging.warning("[WS] 解码图片失败")
                await websocket.send_json({"error": "Invalid image"})
                continue

            t0 = time.time()
            vision_result = VISION.process_frame(frame, target_text=current_target,target_desc=display_target)
            vision_result = convert_numpy(vision_result)
            logging.info(f"[WS] 推理完成，目标: {current_target}, 结果: {vision_result.get('target_info')}, 手: {vision_result.get('hand_info')['center'] if vision_result.get('hand_info') else None}")
            
            if current_target:
                instruction, phase = GUIDANCE.generate_guidance(vision_result, current_target)
                logging.info(f"[WS] 指令: {instruction}, 阶段: {phase}")
                if phase == "completed" or (phase == "idle" and ("完成" in instruction or "到手" in instruction)):
                    logging.info("[WS] 目标已完成，重置状态")
                    with state.lock:
                        state.target_label = None
                        state.target_display = None
                        state.target_selected = False
                    GUIDANCE.reset()
            else:
                instruction = ""
                phase = "idle"

            with state.lock:
                state.current_instruction = instruction
                state.last_infer_ms = (time.time() - t0) * 1000

            # 1. State extraction (already calculated in generate_guidance/vision)
            target_info = vision_result["target_info"]
            if target_info and isinstance(target_info.get("mask"), np.ndarray):
                target_info["mask"] = target_info["mask"].tolist()
            
            hand_info = vision_result.get("hand_info")
            if hand_info:
                hand_center = hand_info["center"]  # 注意：现在是一个 tuple (x, y) 或 dict
                # 为了兼容你后面的 guidance.py，如果 guidance 需要 {"x":x, "y":y} 格式：
                hand_center_dict = {"x": hand_center[0], "y": hand_center[1]}
                hand_gesture = hand_info.get("gesture", "None") # 确保 key 名一致
            else:
                hand_center_dict = None
                hand_gesture = "None"
            detections_to_draw = [target_info] if target_info else []
            
            w, h = vision_result["width"], vision_result["height"]
            dist_ratio = 0.0
            if target_info and hand_center_dict:
                tx, ty = target_info["center"][0] / w, target_info["center"][1] / h
                hx, hy = hand_center_dict["x"] / w, hand_center_dict["y"] / h
                dist = ((tx - hx)**2 + (ty - hy)**2)**0.5
                dist_ratio = float(max(0.0, 1.0 - (dist * 2.0)))
            elif target_info:
                dist_ratio = float(target_info.get("area", 0.0))

            await websocket.send_json({
                "instruction":     instruction,
                "phase":           phase,
                "width":           w,
                "height":          h,
                "detections":      [vision_result["target_info"]] if vision_result.get("target_info") else [],
                "hand_center":     {"x": vision_result["hand_info"]["center"][0], "y": vision_result["hand_info"]["center"][1]} if vision_result.get("hand_info") else None,
                "target_detected": vision_result.get("target_info") is not None,
                "hand_detected":   vision_result.get("hand_info") is not None,
                "distance_ratio":  dist_ratio,
                "infer_ms":        round(state.last_infer_ms, 2),
            })
        except WebSocketDisconnect:
            break
        except Exception as e:
            import traceback
            logging.error(f"WS Error: {e}\n{traceback.format_exc()}")
            # 可选：打印当前处理的数据结构，帮助定位
            logging.error(f"Current target: {current_target}")
            logging.error(f"Vision result type: {type(vision_result)}")
            if 'vision_result' in locals():
                logging.error(f"Vision result keys: {vision_result.keys() if isinstance(vision_result, dict) else 'not dict'}")
            break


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
    logging.info("═" * 45)
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)