import time
from typing import Dict, Any, Tuple, List
import logging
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

class DeepGuidanceManager:
    def __init__(self):
        self.current_phase = "idle"
        self._last_speech_time = 0.0
        self._speech_cooldown = 2.0 
        self.target_locked_time = 0.0

    def force_reset(self):
        """强制清理所有状态，迎接新任务"""
        self.current_phase = "searching"
        self._last_speech_time = time.time() - 5.0
        self.target_locked_time = 0.0

    def generate_guidance(self, vision_result: Dict[str, Any], target_label: str) -> Tuple[str, str]:
        now = time.time()
        if self.current_phase == "idle":
            return "", "idle"

        target_info = vision_result.get("target_info")
        hand_center = vision_result.get("hand_center")
        verified = vision_result.get("verified", False)
        
        # 1. 搜索与校验阶段
        if not target_info or not verified:
            self.current_phase = "searching"
            if now - self._last_speech_time > 4.0:
                self._last_speech_time = now
                return f"正在为您仔细寻找并确认{target_label}...", "searching"
            return "", "searching"

        # 2. 锁定目标，等待手部
        if target_info and not hand_center:
            if self.current_phase != "locked":
                self.current_phase = "locked"
                self._last_speech_time = now
                return f"已锁定{target_label}，请伸出右手。", "locked"
            return "", "locked"

        # 3. 3D 空间引导阶段
        self.current_phase = "guiding"
        moves = []
        
        w, h = vision_result["width"], vision_result["height"]
        hx, hy = hand_center["x"], hand_center["y"]
        tx, ty = target_info["center"]
        h_depth = vision_result.get("hand_depth", 0)
        t_depth = vision_result.get("target_depth", 0)

        # XY 轴引导
        dx, dy = (hx - tx) / w, (hy - ty) / h
        if dx > 0.1: moves.append("手向右")
        elif dx < -0.1: moves.append("手向左")
        if dy > 0.1: moves.append("手向下") # 注意像素坐标系Y轴向下
        elif dy < -0.1: moves.append("手向上")

        # Z 轴引导 (基于深度图，假设值越大代表越近)
        depth_diff = h_depth - t_depth
        if depth_diff > 20.0: # 阈值需根据模型输出范围调整
            moves.append("手向后退")
        elif depth_diff < -20.0:
            moves.append("手往前伸")

        # 4. 抓取判定：XY重叠且深度差极小
        if not moves and abs(depth_diff) < 20.0:
            self.current_phase = "idle" # 任务结束
            return "位置完美，请合拢五指抓取！任务结束。", "idle"

        if now - self._last_speech_time < self._speech_cooldown:
            return "", "guiding"

        self._last_speech_time = now
        return "，".join(moves), "guiding"


class UltraGuidanceManager:
    def __init__(self):
        self.current_phase = "idle"
        self._last_speech_time = 0.0
        self._speech_cooldown = 1.5
        self.target_locked_time = 0.0
        self.completed_until = 0.0

    def reset(self):
        """对接 main.py 的重置接口"""
        self.force_reset()

    def force_reset(self):
        """强制清理所有状态，迎接新任务"""
        self.current_phase = "searching"
        # 允许重置后立即说话
        self._last_speech_time = time.time() - 2.0 
        self.target_locked_time = 0.0
        self.completed_until = 0.0
        logging.info("[GUIDANCE] 状态机已强制重置")

    def generate_guidance(self, vision_result, target_label):
        now = time.time()
        if now < self.completed_until: return "", "idle"
        
        target = vision_result.get("target_info")
        hand = vision_result.get("hand_info")
        
        if not target: return f"正在像素级锁定{target_label}...", "searching"
        if not hand: return "目标已锁定，请伸出手。", "locked"

        self.current_phase = "guiding"
        moves = []
        tx, ty = target["center"]
        hx, hy = hand["center"]
        
        tz, hz = target.get("z_depth", 0), hand.get("z_depth", 0)
        logging.info(f"[DEBUG 坐标] 物体(X:{tx}, Y:{ty}, Z:{tz}) | 手(X:{hx}, Y:{hy}, Z:{hz})")

        # --- 治本逻辑：定义你的摄像头视角 ---
        # 模式 A: 平视模式 (摄像头正对人脸/身体)
        # 模式 B: 俯视桌面模式 (摄像头从上往下看桌面)
        CAMERA_VIEW = "B" # 请根据实际情况改成 "A" 或 "B"
        
        # 动态阈值 (屏幕越大，需要的像素容差越大，40在高清画面里可能太小了)
        TOLERANCE_XY = 40
        TOLERANCE_Z = 20
        if CAMERA_VIEW == "A":
            # 平视逻辑 (注意：如果你觉得左右反了，把这里的 大于/小于 互换即可)
            if hx - tx > TOLERANCE_XY: moves.append("向左")
            elif tx - hx > TOLERANCE_XY: moves.append("向右")
            
            if hy - ty > TOLERANCE_XY: moves.append("向上") # OpenCV中Y越大越靠下
            elif ty - hy > TOLERANCE_XY: moves.append("向下")
            
            if hz - tz > TOLERANCE_Z: moves.append("向后缩") # 离镜头太近，往后缩
            elif tz - hz > TOLERANCE_Z: moves.append("向前伸")

        elif CAMERA_VIEW == "B":
            # 俯视桌面逻辑 (彻底重映射)
            # 在俯视中，画面的上下(Y)其实是物理桌面的前后；深度(Z)才是物理的上下悬空
            if hx - tx > TOLERANCE_XY: moves.append("向左")
            elif tx - hx > TOLERANCE_XY: moves.append("向右")
            
            if hy - ty > TOLERANCE_XY: moves.append("向前推") # 手在画面下方，需要往画面上方推
            elif ty - hy > TOLERANCE_XY: moves.append("向后拉")
            
            if hz - tz > TOLERANCE_Z: moves.append("向下压") # 离镜头太近(悬空)，需要往下压
            elif tz - hz > TOLERANCE_Z: moves.append("往上抬")

# --- 4. 增强版抓取判定逻辑 ---  
        # 1. 深度贴合：深度差在 30 以内 (放宽了10)
        depth_match = abs(hz - tz) < 30.0
        
        # 2. 空间重合：如果 Mask 丢失了，改用中心点距离判定 (双重保险)
        # 即使 SAM 没识别到接触，只要手心距离物体中心在 50 像素内也算
        dist_xy = ((hx - tx)**2 + (hy - ty)**2)**0.5
        position_match = hand.get("is_touching", False) or (dist_xy < 55)
        
        # 3. 动作意图：捏合距离放宽到 0.1
        pinch_match = hand.get("pinch_dist", 1.0) < 0.11

        # 4. 持续性判定 (可选)：防止单帧误判
        # 如果你觉得还是不灵敏，可以去掉这个 debug 打印，直接看结果
        logging.info(f"[GRAB_DEBUG] 深度:{depth_match}({abs(hz-tz):.1f}) | 位置:{position_match} | 捏合:{pinch_match}({hand.get('pinch_dist'):.2f})")

        if position_match and depth_match and pinch_match:
            self.completed_until = now + 4.0
            return "检测到抓取动作，任务圆满完成！", "idle"

        if now - self._last_speech_time > 1.5:
            self._last_speech_time = now
            return "，".join(moves) if moves else "手指请尝试抓取", "guiding"
        return "", "guiding"

GUIDANCE = UltraGuidanceManager() # 替换为更强大的引导管理器
#GUIDANCE = DeepGuidanceManager()
# Global instance for main.py to import
#GUIDANCE = GuidanceManager()
