import time
import random
import numpy as np
from typing import Dict, Any, Tuple

class GuidanceManager:
    def __init__(self, use_chinese: bool = True):
        self.use_chinese = use_chinese
        self._reset_state()

        # Tuning constants
        self.ALIGN_THRESH    = 0.12   # normalised distance for X/Y alignment
        self.CLOSE_THRESH    = 0.08   # normalised distance to trigger "grasp"
        self.HOLD_SEC        = 0.8    # seconds hand must stay aligned before "done"
        self.SEARCH_TIMEOUT  = 12.0   # seconds before switching "scan" → "lost"

        # Phrase bank — keeps TTS varied and natural
        self.i18n = {
            "zh": {
                "scan":         ["正在为您寻找 {label}…", "四处扫描中，请稍候。", "我还没看到 {label}，继续寻找…"],
                "lost":         ["我看不到 {label} 了。请把它移回镜头范围内。", "目标 {label} 已移出视野，请调整相机。"],
                "hand_missing": ["已发现 {label}！请伸出您的手，我来引导您。", "看到了！请把手举起来。"],
                "task_done":    ["完成！您已成功拿到 {label}。", "太棒了，{label} 到手了！还需要找什么吗？"],
                "grasp":        ["对准了，现在抓！", "就在这里，握住它！"],
                "almost":       ["快到了，再往前一点点。", "马上就能碰到了，继续伸手。"],
                "moves": {
                    "left":     ["往左一点", "稍微向左"],
                    "right":    ["往右一点", "稍微向右"],
                    "up":       ["往上抬一点", "手再高一些"],
                    "down":     ["往下放一点", "手低一些"],
                    "forward":  ["再往前伸", "向前探一点"],
                    "backward": ["往后收一点", "稍微退一点"],
                },
            },
            "en": {
                "scan":         ["Searching for {label}…", "Scanning… hang on.", "Still looking for {label}."],
                "lost":         ["I've lost sight of {label}. Please keep it in view.", "Target out of frame. Adjust the camera."],
                "hand_missing": ["Found {label}! Reach out your hand so I can guide you.", "Target locked — show me your hand."],
                "task_done":    ["Done! You've got {label}.", "Success! Anything else?"],
                "grasp":        ["Aligned — grab it now!", "Right here, take it!"],
                "almost":       ["Almost there, reach a tiny bit further.", "So close — just a little more."],
                "moves": {
                    "left":     ["a bit left", "move left"],
                    "right":    ["a bit right", "move right"],
                    "up":       ["move up", "raise your hand"],
                    "down":     ["move down", "lower your hand"],
                    "forward":  ["reach forward", "stretch further"],
                    "backward": ["pull back slightly", "a little closer to you"],
                },
            },
        }

        # Per-key cooldown to prevent repeating the same variant too quickly
        self._last_said:  Dict[str, str]  = {}
        self._last_time:  Dict[str, float] = {}
        self._cooldown = 4.0   # seconds before we allow repeating same phrase key

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _reset_state(self):
        self.phase              = "idle"
        self.search_started_at  = time.time()
        self.grab_since         = None
        self.completed_until    = 0.0
        self.last_hand_time     = 0.0
        self.last_hand_center   = None
        
        # Robust Target Hysteresis
        self.last_target_info   = None
        self.last_target_time   = 0.0

    def reset(self):
        """Call when user gives a new search command."""
        self._reset_state()

    def _pick(self, key: str, label: str = "") -> str:
        """Pick a phrase, maintaining it until cooldown expires to avoid UI flickering."""
        lang = "zh" if self.use_chinese else "en"
        pool = self.i18n[lang].get(key, ["…"])
        now  = time.time()

        if key not in self._last_said or (now - self._last_time.get(key, 0) > self._cooldown):
            last = self._last_said.get(key)
            choices = [p for p in pool if p != last] or pool
            chosen = random.choice(choices).format(label=label)
            self._last_said[key] = chosen
            self._last_time[key] = now
            return chosen

        return self._last_said[key]

    def _pick_move(self, direction: str) -> str:
        lang = "zh" if self.use_chinese else "en"
        pool = self.i18n[lang]["moves"].get(direction, [direction])
        # Smoothly cycle variants every 2 seconds rather than every frame
        idx = int(time.time() / 2.0) % len(pool)
        return pool[idx]

    def _set_phase(self, phase: str):
        if self.phase != phase:
            self.phase = phase
            if phase == "searching":
                self.search_started_at = time.time()

    # ── Main guidance generator ───────────────────────────────────────────────

    def generate_guidance(self, vision_result: Dict[str, Any], target_label: str) -> Tuple[str, str]:
        now = time.time()

        # Still celebrating a completed grab
        if now < self.completed_until:
            return self._pick("task_done", target_label), "completed"

        target_info = vision_result.get("target_info")
        hand_center = vision_result.get("hand_center")
        h = vision_result.get("height", 480)
        w = vision_result.get("width",  640)

        if hand_center:
            self.last_hand_time = now
            self.last_hand_center = hand_center
        has_hand_logical = hand_center is not None or (now - self.last_hand_time < 5.0)

        # ── Target Hysteresis (Adaptive) ──────────────────────────────────────
        # If no hand is visible (user panning camera), coast for 4.0s. Blind users
        # take time to hear the audio and pan, during which motion blur Drops YOLO tracking. 1.5s is too fast to fail.
        # If hand IS visible (user is reaching), they will occlude the camera, coast for 10s.
        target_ttl = 10.0 if has_hand_logical else 4.0
        
        if target_info:
            self.last_target_info = target_info
            self.last_target_time = now
        elif self.last_target_info and (now - self.last_target_time < target_ttl):
            target_info = self.last_target_info

        # ── Phase: Searching ──────────────────────────────────────────────────
        if not target_info:
            self.last_target_info = None  # fully expired
            self._set_phase("searching")
            elapsed = now - self.search_started_at
            if elapsed >= self.SEARCH_TIMEOUT:
                # Add specific instruction for blind user
                base_txt = self._pick("lost", target_label)
                if self.use_chinese:
                    return f"{base_txt} 请试着慢慢向四周转动镜头。", "searching"
                else:
                    return f"{base_txt} Try panning the camera slowly.", "searching"
            return self._pick("scan", target_label), "searching"

        # ── Phase: Target found, waiting for hand ─────────────────────────────
        if not has_hand_logical:
            self._set_phase("locked")
            
            # CAMERA GUIDANCE: Tell the user how to move their camera to center the object
            tx = target_info["center"][0] / w - 0.5
            ty = target_info["center"][1] / h - 0.5
            
            cam_moves = []
            T_cam = 0.20  # If object is > 20% off center, warn user
            lang = "zh" if self.use_chinese else "en"
            
            if tx < -T_cam:
                cam_moves.append("向左转" if lang == "zh" else "pan left")
            elif tx > T_cam:
                cam_moves.append("向右转" if lang == "zh" else "pan right")
                
            if ty < -T_cam:
                cam_moves.append("往上抬" if lang == "zh" else "tilt up")
            elif ty > T_cam:
                cam_moves.append("往下压" if lang == "zh" else "tilt down")
                
            if cam_moves:
                dirs = "，".join(cam_moves) if lang == "zh" else " and ".join(cam_moves)
                txt = f"在边缘，请将镜头{dirs}。" if lang == "zh" else f"Target near edge, please {dirs}."
                return txt, "locked"
                
            # INITIAL BEARING: Provide exact relative position for the blind user to initiate their reach!
            pos_y = ""
            if ty < -0.05: pos_y = "上" if lang == "zh" else "top"
            elif ty > 0.05: pos_y = "下" if lang == "zh" else "bottom"
            
            pos_x = ""
            if tx < -0.05: pos_x = "左" if lang == "zh" else "left"
            elif tx > 0.05: pos_x = "右" if lang == "zh" else "right"
            
            if pos_x or pos_y:
                pos_zh = f"{pos_x}{pos_y}方"
                pos_en = f"{pos_y} {pos_x}".strip()
                pos = pos_zh if lang == "zh" else pos_en
                txt = f"发现{target_label}，在画面的{pos}，请向{pos}伸手。" if lang == "zh" else f"Found {target_label} on the {pos}. Please reach {pos}."
                return txt, "locked"
            else:
                txt = f"发现{target_label}，在正前方，请直接向前伸手。" if lang == "zh" else f"Found {target_label} straight ahead. Please reach forward."
                return txt, "locked"

        # ── Phase: Guiding hand to target ─────────────────────────────────────
        self._set_phase("guiding")
        active_hand = hand_center or getattr(self, 'last_hand_center', None)
        if not active_hand:
            # Fallback if both are somehow None (shouldn't happen with has_hand_logical)
            return self._pick("scan", target_label), "searching"
            
        hx = active_hand["x"] / w
        hy = active_hand["y"] / h
        tx = target_info["center"][0] / w
        ty = target_info["center"][1] / h
        dx, dy     = hx - tx, hy - ty
        norm_dist  = float(np.hypot(dx, dy))
        area_ratio = target_info.get("area", 0.0)

        aligned = abs(dx) <= self.ALIGN_THRESH and abs(dy) <= self.ALIGN_THRESH
        # Relax close threshold: if the hand enters the 12% radius, it's touching.
        close   = norm_dist < 0.12

        if aligned and close:
            # Instant completion! Blind grasps don't hover, they swipe/snatch.
            self.completed_until = now + 4.0
            self.last_target_info = None  # Immediately drop hysteresis ghost so it doesn't guide against an empty desk
            return self._pick("task_done", target_label), "idle"

        # Build natural directional instruction
        moves = []
        T = 0.07
        if   dx >  T: moves.append("left")
        elif dx < -T: moves.append("right")
        if   dy >  T: moves.append("up")
        elif dy < -T: moves.append("down")
        if area_ratio < 0.035:  moves.append("forward")
        elif area_ratio > 0.28: moves.append("backward")

        if not moves:
            return self._pick("almost"), "guiding"

        parts = [self._pick_move(m) for m in moves]
        sep   = "，" if self.use_chinese else ", "
        return sep.join(parts), "guiding"
