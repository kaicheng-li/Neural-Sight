import time
from typing import Dict, Any, Tuple, List

class GuidanceManager:
    def __init__(self, use_chinese=True):
        self.use_chinese = use_chinese
        self.current_phase = "searching"
        self._last_speech_time = 0.0
        self._speech_cooldown = 1.5  # 1.5s interval as requested
        self._last_moves = tuple()
        self.completed_until = 0.0
        self.search_started_at = time.time()
        
        # State locks
        self._lock_notified = False
        self._hand_notified = False
        
        self.last_target_info = None
        self.last_hand_center = None

    def reset(self):
        self.current_phase = "searching"
        self._lock_notified = False
        self._hand_notified = False
        self._last_moves = tuple()
        self._last_speech_time = 0.0
        self.completed_until = 0.0
        self.search_started_at = time.time()

    def generate_guidance(self, vision_result: Dict[str, Any], target_label: str) -> Tuple[str, str]:
        now = time.time()
        moves = []

        # 1. 任务已结束
        if now < self.completed_until:
            return "任务已结束，您可以开始新的搜索。", "completed"

        target_info = vision_result.get("target_info")
        hand_center = vision_result.get("hand_center")
        h, w = vision_result.get("height", 480), vision_result.get("width", 640)

        # 2. 没有检测到目标
        if not target_info:
            self.current_phase = "searching"
            # 修复点：如果是搜索开始的前 2 秒，或者每隔 5 秒提醒一次，确保初始一定有语音
            if now - self.search_started_at < 0.5 or (now - self._last_speech_time > 5.0):
                msg = f"收到，正在寻找{target_label}。"
                self._last_speech_time = now
                return msg, "searching"
            return "", "searching" # 后续帧保持安静

        # 3. 检测到目标，优先判定抓取（mask/手势）
        if vision_result.get("hand_on_target", False):
            self.completed_until = now + 4.0
            self.current_phase = "idle"
            return "抓到了，指引完成！任务结束。", "idle"

        gesture = vision_result.get("hand_gesture", "None")
        if gesture and ("fist" in gesture.lower() or "抓" in gesture or "拳" in gesture):
            self.completed_until = now + 4.0
            self.current_phase = "idle"
            return "抓到了，指引完成！任务结束。", "idle"

        # 4. 检测到目标但没检测到手（locked分支）
        if not hand_center:
            # 如果从搜索进入锁定，立即播报
            is_new_lock = (self.current_phase != "locked")
            self.current_phase = "locked"
            if is_new_lock or (now - self._last_speech_time > 4.0):
                self._last_speech_time = now
                return f"已找到{target_label}，请伸出右手开始引导。", "locked"
            return "", "locked"

        # 5. 检测到目标且检测到手（guiding分支）
        is_new_guiding = (self.current_phase != "guiding")
        self.current_phase = "guiding"
        if is_new_guiding:
            self._hand_notified = True
            return "看到手了，正在引导。", "guiding"

        # 方向引导
        hx, hy = hand_center["x"] / w, hand_center["y"] / h
        tx, ty = target_info["center"][0] / w, target_info["center"][1] / h
        dx, dy = hx - tx, hy - ty
        area_ratio = target_info.get("area", 0.0)

        T = 0.08
        if dx > T:
            moves.append("手向右")
        elif dx < -T:
            moves.append("手向左")
        if dy > T:
            moves.append("手向上")
        elif dy < -T:
            moves.append("手向下")
        if area_ratio < 0.04:
            moves.append("手向前伸")
        elif area_ratio > 0.3:
            moves.append("手向后缩")

        is_cooldown = (now - self._last_speech_time < self._speech_cooldown)
        current_moves = tuple(sorted(moves))
        if is_cooldown:
            return "", "guiding"

        if not moves:
            self._last_speech_time = now
            return "手就在目标上方，请合拢五指抓取。", "guiding"

        self._last_moves = current_moves
        self._last_speech_time = now
        return "，".join(moves), "guiding"

# Global instance for main.py to import
GUIDANCE = GuidanceManager()
