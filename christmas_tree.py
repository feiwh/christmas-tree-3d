# -*- coding: utf-8 -*-

import math
import os
import random
import threading
import time
import tkinter as tk
import urllib.request
from tkinter import filedialog

import numpy as np
import pygame

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import mediapipe as mp
except ImportError:
    mp = None


# ============================================================
# 1. 摄像头手势追踪线程 (OpenCV + MediaPipe 双版本兼容)
# ============================================================
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")


def open_camera_robust():
    """在 Windows/PyCharm 下优先用 DirectShow(CAP_DSHOW) 尝试多个设备号，避免 MSMF 卡死或打不开。"""
    if os.name == "nt":
        backends = [
            ("CAP_DSHOW", cv2.CAP_DSHOW),
            ("CAP_MSMF", cv2.CAP_MSMF),
            ("DEFAULT", None),
        ]
    else:
        backends = [("DEFAULT", None)]

    for cam_idx in (0, 1, 2):
        for name, backend in backends:
            try:
                cap = cv2.VideoCapture(cam_idx, backend) if backend is not None else cv2.VideoCapture(cam_idx)
                if cap is not None and cap.isOpened():
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
                    # 预热读取一帧确认真的能出图
                    ok, frame = cap.read()
                    if ok and frame is not None and frame.size > 0:
                        print(f"[摄像头] 成功打开设备 #{cam_idx} (后端: {name})")
                        return cap
                if cap is not None:
                    cap.release()
            except Exception as e:
                print(f"[摄像头] 尝试设备 #{cam_idx} ({name}) 失败: {e}")
    return None


class HandTracker:
    def __init__(self):
        self.enabled = False
        self.running = False
        self.thread = None
        self.lock = threading.Lock()
        self.gesture = "none"       # 'fist' | 'open' | 'pinch' | 'neutral' | 'none'
        self.hand_x = None          # 镜像后的归一化 X (0=左, 1=右)
        self.vx = 0.0               # 水平挥手速度 (+向右, -向左)
        self.preview_surface = None # Pygame 预览画面
        self.status_text = "摄像头未开启 (按 C 开启)"
        self._prev_x = None

    def start(self):
        if self.running:
            return
        if cv2 is None or mp is None:
            self.status_text = "缺少 opencv-python 或 mediapipe"
            print("[手势] 请先安装依赖: pip install opencv-python mediapipe")
            return

        self.running = True
        self.enabled = True
        self.status_text = "正在打开摄像头..."
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        self.enabled = False
        with self.lock:
            self.gesture = "none"
            self.vx = 0.0
            self.preview_surface = None
            self.status_text = "手势已关闭 (按 C 开启)"
        self._prev_x = None

    def toggle(self):
        if self.running:
            self.stop()
        else:
            self.start()

    @staticmethod
    def _classify(lm):
        wrist = lm[0]
        hand_scale = math.hypot(lm[0].x - lm[9].x, lm[0].y - lm[9].y) or 0.2

        tips = (8, 12, 16, 20)
        pips = (6, 10, 14, 18)
        ext = [False, False, False, False]
        four_extended = 0
        tip_ratio_sum = 0.0
        for idx_f, (tip_i, pip_i) in enumerate(zip(tips, pips)):
            d_tip = math.hypot(lm[tip_i].x - wrist.x, lm[tip_i].y - wrist.y)
            d_pip = math.hypot(lm[pip_i].x - wrist.x, lm[pip_i].y - wrist.y)
            tip_ratio_sum += d_tip / hand_scale
            if d_tip > d_pip * 1.06:
                ext[idx_f] = True
                four_extended += 1

        avg_open_ratio = tip_ratio_sum / 4.0
        other_three = int(ext[1]) + int(ext[2]) + int(ext[3])

        # 1) 握拳(✊)：平均伸展比例小，极稳抗倾斜
        if avg_open_ratio < 1.32 or four_extended == 0:
            return "fist"

        # 2) 剪刀手(✌️)
        if ext[0] and ext[1] and not ext[2] and not ext[3]:
            v_gap = math.hypot(lm[8].x - lm[12].x, lm[8].y - lm[12].y)
            if v_gap > hand_scale * 0.24:
                return "victory"

        # 3) 严格 3D 捏合(🤏)：防止左右晃手时侧视透视误触
        dz = getattr(lm[4], "z", 0.0) - getattr(lm[8], "z", 0.0)
        pinch_dist_3d = math.sqrt((lm[4].x - lm[8].x) ** 2 + (lm[4].y - lm[8].y) ** 2 + (dz * 0.8) ** 2)
        if pinch_dist_3d < hand_scale * 0.30 and other_three >= 2:
            return "pinch"

        # 4) 五指张开(🖐️)
        if avg_open_ratio > 1.56 or four_extended >= 4:
            return "open"

        return "neutral"

    def _init_detector(self):
        """兼容旧版 mp.solutions.hands 与新版 mediapipe >= 0.10.30 / 1.x Tasks API。"""
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            hands = mp.solutions.hands.Hands(
                max_num_hands=1,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            return "solutions", hands

        # 新版 MediaPipe Tasks API (HandLandmarker)
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        if not os.path.exists(MODEL_PATH):
            with self.lock:
                self.status_text = "首次运行：正在下载手势模型..."
            print(f"[手势] 正在下载 MediaPipe 手势模型到 {MODEL_PATH} ...")
            urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
            print("[手势] 模型下载完成！")

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        landmarker = mp_vision.HandLandmarker.create_from_options(options)
        return "tasks", landmarker

    def _loop(self):
        cap = open_camera_robust()
        if cap is None:
            with self.lock:
                self.status_text = "无法打开摄像头 (请检查权限/占用)"
                self.running = False
                self.enabled = False
            print("[摄像头] 打开失败！请检查：1) 是否被浏览器/微信/腾讯会议占用；2) Windows 设置 -> 隐私和安全性 -> 相机 -> 允许桌面应用访问相机。")
            return

        try:
            api_kind, detector = self._init_detector()
        except Exception as e:
            cap.release()
            with self.lock:
                self.status_text = f"手势模型加载失败"
                self.running = False
                self.enabled = False
            print(f"[手势] 初始化检测器失败: {e}")
            return

        with self.lock:
            self.status_text = "手势追踪中"

        start_ms = int(time.time() * 1000)
        try:
            while self.running:
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.02)
                    continue

                frame = cv2.flip(frame, 1)  # 镜像，确保手往右挥画面往右
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                lm = None
                if api_kind == "solutions":
                    res = detector.process(rgb)
                    if res.multi_hand_landmarks:
                        lm = res.multi_hand_landmarks[0].landmark
                else:
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                    ts_ms = max(1, int(time.time() * 1000) - start_ms)
                    res = detector.detect_for_video(mp_img, ts_ms)
                    if res.hand_landmarks:
                        lm = res.hand_landmarks[0]

                gesture = "none"
                vx = 0.0
                if lm is not None:
                    gesture = self._classify(lm)

                    # 手掌中心 X (0=左, 1=右)
                    cur_x = lm[9].x
                    if self._prev_x is not None:
                        vx = cur_x - self._prev_x
                    self._prev_x = cur_x

                    # 在小窗画面绘制关键点
                    h, w = rgb.shape[:2]
                    for pt in lm:
                        cv2.circle(rgb, (int(pt.x * w), int(pt.y * h)), 3, (122, 212, 255), -1)
                else:
                    self._prev_x = None

                small = cv2.resize(rgb, (192, 144))
                surf = pygame.image.frombuffer(small.tobytes(), (192, 144), "RGB")

                with self.lock:
                    self.gesture = gesture
                    self.vx = vx
                    self.preview_surface = surf
        finally:
            detector.close()
            cap.release()

    def read(self):
        with self.lock:
            vx = self.vx
            self.vx = 0.0  # 消费掉单帧速度，避免重复累加
            return self.gesture, vx, self.preview_surface, self.status_text


# ============================================================
# 2. 发光粒子精灵生成 (Additive Bloom)
# ============================================================
def make_glow_sprite(inner_rgb, mid_rgb, outer_rgb, size=48):
    surf = pygame.Surface((size, size), pygame.SRCALPHA)
    half = size / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    dist = np.sqrt((xx - half + 0.5) ** 2 + (yy - half + 0.5) ** 2) / half
    dist = np.clip(dist, 0.0, 1.0)

    rgb = np.zeros((size, size, 3), dtype=np.float32)
    alpha = np.zeros((size, size), dtype=np.float32)

    # 三段柔和径向衰减
    m1 = dist < 0.25
    t1 = dist[m1] / 0.25
    for c in range(3):
        rgb[m1, c] = inner_rgb[c] * (1 - t1) + mid_rgb[c] * t1
    alpha[m1] = 255 * (1 - 0.18 * t1)

    m2 = (dist >= 0.25) & (dist < 0.6)
    t2 = (dist[m2] - 0.25) / 0.35
    for c in range(3):
        rgb[m2, c] = mid_rgb[c] * (1 - t2) + outer_rgb[c] * t2
    alpha[m2] = 210 * (1 - 0.78 * t2)

    m3 = dist >= 0.6
    t3 = (dist[m3] - 0.6) / 0.4
    for c in range(3):
        rgb[m3, c] = outer_rgb[c] * (1 - t3)
    alpha[m3] = 46 * (1 - t3) ** 1.6

    # 预乘到 RGB 以便 BLEND_RGB_ADD 高速叠加
    factor = (alpha / 255.0)[..., None]
    premul = np.clip(rgb * factor, 0, 255).astype(np.uint8)
    pygame.surfarray.blit_array(surf, np.transpose(premul, (1, 0, 2)))
    return surf.convert()


def make_background(w, h):
    bg = pygame.Surface((w, h))
    yy, xx = np.mgrid[0:h, 0:w]
    dx = (xx - w * 0.5) / (max(w, h) * 0.65)
    dy = (yy - h * 0.46) / (max(w, h) * 0.65)
    r = np.clip(np.sqrt(dx * dx + dy * dy), 0.0, 1.0)

    c_in = np.array([15, 35, 86], dtype=np.float32)
    c_mid = np.array([6, 16, 44], dtype=np.float32)
    c_out = np.array([1, 3, 10], dtype=np.float32)

    arr = np.zeros((h, w, 3), dtype=np.float32)
    m = r < 0.45
    t1 = (r[m] / 0.45)[..., None]
    arr[m] = c_in * (1 - t1) + c_mid * t1
    t2 = ((r[~m] - 0.45) / 0.55)[..., None]
    arr[~m] = c_mid * (1 - t2) + c_out * t2

    pygame.surfarray.blit_array(bg, np.transpose(arr.astype(np.uint8), (1, 0, 2)))
    return bg.convert()


def get_cn_font(size, italic=False):
    for name in ("microsoftyahei", "simhei", "pingfangsc", "notosanscjk", "arial"):
        path = pygame.font.match_font(name)
        if path:
            f = pygame.font.Font(path, size)
            f.set_italic(italic)
            return f
    return pygame.font.SysFont(None, size, italic=italic)


def get_script_font(size):
    for name in ("segoe script", "brush script mt", "lucida handwriting", "georgia"):
        path = pygame.font.match_font(name)
        if path:
            f = pygame.font.Font(path, size)
            f.set_italic(True)
            return f
    return get_cn_font(size, italic=True)


# ============================================================
# 3. 3D 圣诞树、雪橇、礼盒与照片墙数据生成
# ============================================================
TREE_HEIGHT = 410.0
TREE_BASE_Y = 195.0
TREE_TOP_Y = TREE_BASE_Y - TREE_HEIGHT
TREE_MAX_RADIUS = 165.0
SPIRAL_TURNS = 4.85


def build_sleigh_points():
    strokes = [
        [(-120, 38), (-92, 46), (-50, 44), (-10, 32), (8, 18)],
        [(-114, 48), (-76, 54), (-34, 48), (6, 30)],
        [(-124, 10), (-110, 30), (-70, 34), (-32, 26), (-12, 6), (-24, -4), (-42, 6), (-72, 10), (-106, 4), (-124, 10)],
        [(-112, 4), (-116, -12), (-96, -18), (-82, -6)],
        [(-80, 6), (-78, -14), (-64, -26), (-50, -14), (-48, 6)],
        [(-70, -24), (-62, -38), (-48, -32), (-54, -22)],
        [(-24, 2), (18, 0), (54, -6)],
        [(46, -4), (76, -10), (96, -18), (108, -28)],
        [(48, 4), (74, 2), (92, -6)],
        [(92, -14), (104, -36), (122, -40), (116, -28), (102, -22)],
        [(104, -38), (100, -56), (92, -62)],
        [(100, -50), (110, -60)],
        [(108, -38), (118, -54), (128, -58)],
        [(54, 4), (40, 22), (30, 34)],
        [(60, 4), (52, 24), (46, 34)],
        [(88, -6), (106, 6), (122, 0)],
        [(92, -8), (114, -4), (130, -14)],
        [(-135, 58), (-60, 52), (30, 32), (135, 6)],
    ]
    pts = []
    for seg in strokes:
        for i in range(len(seg) - 1):
            x1, y1 = seg[i]
            x2, y2 = seg[i + 1]
            dist = math.hypot(x2 - x1, y2 - y1)
            steps = max(4, int(dist / 3.6))
            for s in range(steps + 1):
                u = s / steps
                pts.append({
                    "lx": x1 + (x2 - x1) * u + random.uniform(-2.2, 2.2),
                    "ly": y1 + (y2 - y1) * u + random.uniform(-2.2, 2.2),
                    "size": random.uniform(6, 13),
                    "vx": random.uniform(-40, 220),
                    "vy": random.uniform(-160, 160),
                    "phase": random.uniform(0, math.tau),
                    "kind": "sleigh" if random.random() < 0.72 else "white",
                })
    return pts


def build_gift_box():
    cx, cy, cz = 146.0, TREE_BASE_Y - 12.0, 68.0
    half = 14.0
    corners = [
        (-half, -half, -half), (half, -half, -half),
        (half, half, -half), (-half, half, -half),
        (-half, -half, half), (half, -half, half),
        (half, half, half), (-half, half, half),
    ]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    pts = []
    for a, b in edges:
        for s in range(9):
            u = s / 8.0
            pts.append((
                cx + corners[a][0] + (corners[b][0] - corners[a][0]) * u,
                cy + corners[a][1] + (corners[b][1] - corners[a][1]) * u,
                cz + corners[a][2] + (corners[b][2] - corners[a][2]) * u,
                "gold", 9,
            ))
    for s in np.linspace(-half, half, 9):
        pts.append((cx, cy + s, cz + half + 0.5, "white", 11))
        pts.append((cx + half + 0.5, cy + s, cz, "white", 11))
        pts.append((cx + s, cy - half - 0.5, cz, "gold", 11))
        pts.append((cx, cy - half - 0.5, cz + s, "gold", 11))
    return pts


def make_default_photo_surfaces():
    themes = [
        ((26, 47, 107), (95, 59, 140), "Merry Christmas", "2026 · Winter Magic"),
        ((74, 27, 61), (179, 70, 98), "Warm Wishes", "星光与雪夜"),
        ((17, 42, 74), (45, 110, 163), "Starry Night", "浪漫平安夜"),
        ((47, 30, 84), (122, 73, 153), "Sweet Memory", "此刻即永恒"),
        ((26, 58, 74), (63, 132, 150), "Snowfall", "初雪与约定"),
        ((82, 34, 56), (168, 75, 88), "Joy & Peace", "圣诞快乐"),
        ((22, 36, 71), (56, 89, 153), "Polar Glow", "极光与愿望"),
        ((59, 36, 84), (128, 76, 138), "Together", "岁岁年年"),
    ]
    f_title = get_script_font(26)
    f_sub = get_cn_font(16)
    surfaces = []
    for c1, c2, title, sub in themes:
        w, h = 240, 300
        s = pygame.Surface((w, h))
        for y in range(h):
            t = y / h
            col = (
                int(c1[0] * (1 - t) + c2[0] * t),
                int(c1[1] * (1 - t) + c2[1] * t),
                int(c1[2] * (1 - t) + c2[2] * t),
            )
            pygame.draw.line(s, col, (0, y), (w, y))
        for _ in range(14):
            bx, by, br = random.randint(20, w - 20), random.randint(20, h - 60), random.randint(8, 24)
            dot = pygame.Surface((br * 2, br * 2), pygame.SRCALPHA)
            pygame.draw.circle(dot, (255, 255, 255, 34), (br, br), br)
            s.blit(dot, (bx - br, by - br))
        t_surf = f_title.render(title, True, (255, 232, 185))
        s.blit(t_surf, t_surf.get_rect(center=(w // 2, 165)))
        sub_surf = f_sub.render(sub, True, (235, 242, 255))
        s.blit(sub_surf, sub_surf.get_rect(center=(w // 2, 215)))
        surfaces.append(s.convert())
    return surfaces


def load_photos_from_paths(paths):
    loaded = []
    for p in paths:
        try:
            img = pygame.image.load(p).convert()
            # 居中裁剪成 4:5 拍立得比例
            iw, ih = img.get_size()
            target_ratio = 240 / 300
            if iw / ih > target_ratio:
                nw = int(ih * target_ratio)
                rect = pygame.Rect((iw - nw) // 2, 0, nw, ih)
            else:
                nh = int(iw / target_ratio)
                rect = pygame.Rect(0, (ih - nh) // 2, iw, nh)
            cropped = img.subsurface(rect).copy()
            loaded.append(pygame.transform.smoothscale(cropped, (240, 300)))
        except Exception:
            pass
    return loaded


def build_photo_cards(surfaces):
    cards = []
    n = len(surfaces)
    for i, surf in enumerate(surfaces):
        ang = (i / max(1, n)) * math.tau
        ring = 1.0 if i % 2 == 0 else 0.78
        rad = (160 + (i % 3) * 26) * ring
        y_off = ((i % 3) - 1) * 58 - 40
        cards.append({
            "surf": surf,
            "sx": math.cos(ang) * 24,
            "sy": TREE_BASE_Y - 140 - (i / max(1, n)) * 160,
            "sz": math.sin(ang) * 24,
            "tx": math.cos(ang) * rad,
            "ty": y_off,
            "tz": math.sin(ang) * rad,
            "phase": random.uniform(0, math.tau),
        })
    return cards


# ============================================================
# 4. 主程序
# ============================================================
def main():
    pygame.init()
    W, H = 1280, 800
    screen = pygame.display.set_mode((W, H), pygame.RESIZABLE)
    pygame.display.set_caption("3D 粒子圣诞树 · Python 手势交互版")
    clock = pygame.time.Clock()

    bg = make_background(W, H)
    font_ui = get_cn_font(15)
    font_hint = get_cn_font(18)
    font_merry = get_script_font(44)

    # 预渲染多尺寸发光粒子缓存（提速关键）
    base_sprites = {
        "white": make_glow_sprite((255, 255, 255), (220, 240, 255), (120, 180, 255), 48),
        "ice": make_glow_sprite((240, 250, 255), (125, 195, 255), (45, 115, 255), 48),
        "gold": make_glow_sprite((255, 252, 238), (255, 218, 155), (255, 165, 80), 48),
        "lav": make_glow_sprite((255, 246, 255), (220, 196, 255), (145, 110, 255), 48),
        "sleigh": make_glow_sprite((255, 250, 245), (255, 218, 195), (145, 180, 255), 48),
    }
    sprite_cache = {}

    def get_sprite(kind, sz):
        q = max(4, min(48, (int(sz) // 2) * 2))
        key = (kind, q)
        if key not in sprite_cache:
            sprite_cache[key] = pygame.transform.smoothscale(base_sprites[kind], (q, q))
        return sprite_cache[key]

    # 生成背景星空、飘落发光雪花、外围 3D 环绕流光萤火与流星
    bg_stars = [
        [random.random(), random.random(), random.uniform(4, 10), random.uniform(0.01, 0.03),
         random.uniform(0, math.tau), "gold" if random.random() < 0.2 else "ice"]
        for _ in range(170)
    ]
    ambient_snow = [
        [random.random(), random.random(), random.uniform(6, 14), random.uniform(0.028, 0.065),
         random.uniform(0.01, 0.025), random.uniform(0.6, 1.5), random.uniform(0, math.tau)]
        for _ in range(85)
    ]
    ambient_fireflies = [
        {
            "ang": random.uniform(0, math.tau),
            "rad": random.uniform(215, 520),
            "y": random.uniform(-240, 230),
            "spd": random.choice((-1, 1)) * random.uniform(0.08, 0.18),
            "bob_a": random.uniform(12, 24),
            "bob_s": random.uniform(0.7, 1.6),
            "sz": random.uniform(7, 14),
            "phase": random.uniform(0, math.tau),
            "kind": "gold" if random.random() < 0.42 else ("ice" if random.random() < 0.55 else "lav"),
        }
        for _ in range(110)
    ]
    shooting_stars = []
    next_meteor_t = 2.5
    fly_trail = []

    # 背景音乐初始化（自动查找同目录 一丝不挂.mp3，按 M 可开关/选择音频）
    music_on = False
    music_loaded = False
    bgm_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "一丝不挂.mp3")
    try:
        pygame.mixer.init()
        if os.path.exists(bgm_path):
            pygame.mixer.music.load(bgm_path)
            pygame.mixer.music.set_volume(0.68)
            pygame.mixer.music.play(-1)
            music_loaded = True
            music_on = True
            print("[音乐] 已自动加载并播放 一丝不挂.mp3")
    except Exception as e:
        print(f"[音乐] 音频初始化跳过: {e}")

    # 生成 3D 圣诞树粒子 (2200 颗，在纯 Python + Pygame 中稳定 60 FPS)
    N = 2200
    h_arr = np.power(np.random.rand(N), 0.78)
    y_arr = TREE_BASE_Y - h_arr * TREE_HEIGHT + np.random.uniform(-6, 6, N)
    tier = np.sin(h_arr * math.pi * 10.0) * 0.075
    cone_r = np.maximum(2.0, (1.0 - h_arr) * TREE_MAX_RADIUS * (1.0 + tier))
    rad_fill = np.where(np.random.rand(N) < 0.72, np.random.uniform(0.72, 1.04, N), np.sqrt(np.random.rand(N)) * 0.75)
    r_arr = cone_r * rad_fill
    ang_arr = np.random.uniform(0, math.tau, N)

    bx = np.cos(ang_arr) * r_arr
    by = y_arr
    bz = np.sin(ang_arr) * r_arr

    ex_ang = ang_arr + np.random.uniform(-0.8, 0.8, N)
    ex_rad = np.random.uniform(190, 500, N)
    ex_x = np.cos(ex_ang) * ex_rad
    ex_y = np.random.uniform(-200, 150, N)
    ex_z = np.sin(ex_ang) * ex_rad

    is_orn = np.random.rand(N) < 0.085
    p_kinds = [
        ("gold" if random.random() < 0.65 else "lav") if is_orn[i]
        else ("ice" if random.random() < 0.45 else "white")
        for i in range(N)
    ]
    p_sizes = np.where(is_orn, np.random.uniform(13, 22, N), np.random.uniform(5, 11, N))
    p_keep = h_arr < 0.24

    sleigh_pts = build_sleigh_points()
    gift_pts = build_gift_box()

    # 自动加载同目录及 ./photos 文件夹中的图片（若有）
    base_dir = os.path.dirname(os.path.abspath(__file__))
    photo_files = []
    for folder in (base_dir, os.path.join(base_dir, "photos")):
        if os.path.isdir(folder):
            for f in sorted(os.listdir(folder)):
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
                    photo_files.append(os.path.join(folder, f))
    init_surfs = load_photos_from_paths(photo_files) if photo_files else []
    if not init_surfs:
        init_surfs = make_default_photo_surfaces()
    photo_cards = build_photo_cards(init_surfs)

    # 状态机
    phase = "idle_wait"      # 'idle_wait' -> 'sleigh_enter' -> 'sleigh_shatter' -> 'growing' -> 'ready' -> 'finale_morph' -> 'sleigh_flyaway' -> 'ended'
    intro_first_gesture = None  # 必须先握拳再张手，或先张手再握拳，才召唤雪橇进场
    mode = "tree"            # 'tree' | 'photos'
    sleigh_enter_p = 0.0
    sleigh_shatter_p = 0.0
    grow_p = 0.0
    finale_morph_p = 0.0
    fly_away_p = 0.0
    photo_mix = 0.0

    rot_y = 0.0
    target_rot_y = 0.0
    rot_x = 0.16
    target_rot_x = 0.16
    swipe_vel = 0.0

    grabbed_idx = -1
    grab_mix = 0.0
    grab_offset_x = 0.0
    last_switch_time = 0.0

    dragging = False
    drag_moved = False
    last_mx, last_my = 0, 0
    rendered_card_rects = []

    gesture_window = []
    last_mode_switch_t = 0.0
    last_hand_move_t = 0.0
    pinch_hold_frames = 0

    tracker = HandTracker()
    tracker.start()  # 默认尝试开启摄像头手势追踪

    def project_pt(x, y, z):
        cy, sy = math.cos(rot_y), math.sin(rot_y)
        x1 = x * cy - z * sy
        z1 = x * sy + z * cy
        cx, sx = math.cos(rot_x), math.sin(rot_x)
        y2 = y * cx - z1 * sx
        z2 = y * sx + z1 * cx
        fov = min(W, H) * 0.78
        denom = 660.0 + z2
        if denom <= 25:
            return None
        sc = fov / denom
        return W * 0.5 + x1 * sc, H * 0.43 + y2 * sc, sc, z2

    def trigger_tree():
        nonlocal phase, sleigh_enter_p, sleigh_shatter_p
        if phase == "idle_wait":
            phase = "sleigh_enter"
            sleigh_enter_p = 0.0
            sleigh_shatter_p = 0.0
            return True
        return False

    def get_frontmost_photo():
        best_i, best_z = 0, 1e9
        for i, c in enumerate(photo_cards):
            pr = project_pt(c["tx"], c["ty"], c["tz"])
            if pr and pr[3] < best_z:
                best_z = pr[3]
                best_i = i
        return best_i

    def switch_grabbed(direction):
        nonlocal grabbed_idx, grab_offset_x
        if grabbed_idx == -1 or not photo_cards:
            return
        grabbed_idx = (grabbed_idx + direction) % len(photo_cards)
        grab_offset_x = -direction * 180.0

    def start_finale_flyaway():
        nonlocal phase, mode, grabbed_idx, finale_morph_p, fly_away_p
        if phase in ("sleigh_enter", "sleigh_wait"):
            phase = "sleigh_flyaway"
            fly_away_p = 0.0
        elif phase not in ("finale_morph", "sleigh_flyaway"):
            mode = "tree"
            grabbed_idx = -1
            phase = "finale_morph"
            finale_morph_p = 0.0
            fly_away_p = 0.0

    def toggle_music():
        nonlocal music_on, music_loaded
        if not music_loaded:
            root = tk.Tk()
            root.withdraw()
            path = filedialog.askopenfilename(
                title="选择陈奕迅 Lonely Christmas (MP3/WAV/OGG)",
                filetypes=[("音频文件", "*.mp3;*.wav;*.ogg")],
            )
            root.destroy()
            if path:
                try:
                    pygame.mixer.music.load(path)
                    pygame.mixer.music.set_volume(0.65)
                    pygame.mixer.music.play(-1)
                    music_loaded = True
                    music_on = True
                except Exception as e:
                    print(f"[音乐] 加载失败: {e}")
            return
        if music_on:
            pygame.mixer.music.pause()
            music_on = False
        else:
            pygame.mixer.music.unpause()
            music_on = True

    def import_photos_dialog():
        nonlocal photo_cards, mode, phase, grow_p
        root = tk.Tk()
        root.withdraw()
        paths = filedialog.askopenfilenames(
            title="选择要导入 3D 照片墙的照片",
            filetypes=[("图片文件", "*.png;*.jpg;*.jpeg;*.webp;*.bmp")],
        )
        root.destroy()
        if paths:
            surfs = load_photos_from_paths(paths)
            if surfs:
                photo_cards = build_photo_cards(surfs)
                phase = "ready"
                grow_p = 1.0
                mode = "photos"

    running = True
    t_now = 0.0

    while running:
        dt = min(0.05, clock.tick(60) / 1000.0)
        t_now += dt

        # ---- 事件处理 ----
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                running = False
            elif ev.type == pygame.VIDEORESIZE:
                W, H = max(640, ev.w), max(480, ev.h)
                screen = pygame.display.set_mode((W, H), pygame.RESIZABLE)
                bg = make_background(W, H)
            elif ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_ESCAPE:
                    if grabbed_idx != -1:
                        grabbed_idx = -1
                    else:
                        running = False
                elif ev.key == pygame.K_SPACE:
                    if phase in ("finale_morph", "sleigh_flyaway", "ended"):
                        pass
                    elif not trigger_tree():
                        phase = "ready"
                        grow_p = 1.0
                        mode = "photos" if mode == "tree" else "tree"
                        if mode == "tree":
                            grabbed_idx = -1
                elif ev.key == pygame.K_r:
                    phase = "idle_wait"
                    intro_first_gesture = None
                    mode = "tree"
                    sleigh_enter_p = 0.0
                    sleigh_shatter_p = 0.0
                    finale_morph_p = 0.0
                    fly_away_p = 0.0
                    grow_p = 0.0
                    photo_mix = 0.0
                    grabbed_idx = -1
                    fly_trail.clear()
                    tracker.start()
                elif ev.key == pygame.K_e:
                    start_finale_flyaway()
                elif ev.key == pygame.K_m:
                    toggle_music()
                elif ev.key == pygame.K_c:
                    tracker.toggle()
                elif ev.key == pygame.K_i:
                    import_photos_dialog()
                elif ev.key == pygame.K_RIGHT:
                    if grabbed_idx != -1:
                        switch_grabbed(1)
                    else:
                        swipe_vel += 0.085
                elif ev.key == pygame.K_LEFT:
                    if grabbed_idx != -1:
                        switch_grabbed(-1)
                    else:
                        swipe_vel -= 0.085
            elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1:
                dragging = True
                drag_moved = False
                last_mx, last_my = ev.pos
            elif ev.type == pygame.MOUSEMOTION and dragging:
                dx = ev.pos[0] - last_mx
                dy = ev.pos[1] - last_my
                if abs(dx) > 3 or abs(dy) > 3:
                    drag_moved = True
                last_mx, last_my = ev.pos
                if grabbed_idx != -1:
                    grab_offset_x += dx * 0.9
                else:
                    target_rot_y += dx * 0.008
                    target_rot_x = max(-0.28, min(0.62, target_rot_x + dy * 0.005))
            elif ev.type == pygame.MOUSEBUTTONUP and ev.button == 1 and dragging:
                dragging = False
                if grabbed_idx != -1 and abs(grab_offset_x) > 120:
                    switch_grabbed(1 if grab_offset_x > 0 else -1)
                elif not drag_moved:
                    if not trigger_tree() and mode == "photos":
                        if grabbed_idx != -1:
                            grabbed_idx = -1
                        else:
                            mx, my = ev.pos
                            for idx, rect in reversed(rendered_card_rects):
                                if rect.collidepoint(mx, my):
                                    grabbed_idx = idx
                                    grab_offset_x = 0.0
                                    break

        # ---- 读取摄像头手势 (5帧滑动多数投票 + 防抖冷却) ----
        raw_g, vx, cam_surf, cam_status = tracker.read()
        if raw_g != "none":
            gesture_window.append(raw_g)
            if len(gesture_window) > 5:
                gesture_window.pop(0)
            g = max(set(gesture_window), key=gesture_window.count)
            votes = gesture_window.count(g)
        else:
            gesture_window.clear()
            g, votes = "none", 0

        if g != "none" and phase not in ("finale_morph", "sleigh_flyaway", "ended"):
            if abs(vx) > 0.012:
                last_hand_move_t = t_now
            hand_is_steady = (t_now - last_hand_move_t) > 0.48

            # 1) 初始等待：必须先握拳再张开五指，或者先张开五指再握拳，才让雪橇开始飞入
            if phase == "idle_wait":
                if votes >= 2 and g in ("fist", "open"):
                    if intro_first_gesture is None:
                        intro_first_gesture = g
                    elif intro_first_gesture != g:
                        trigger_tree()
            elif phase == "ready":
                # 2) 手往哪边挥，照片往哪边移动（晃动期间彻底锁定禁止捏合抓照片）
                if abs(vx) > 0.015:
                    pinch_hold_frames = 0
                    if grabbed_idx != -1:
                        grab_offset_x += vx * 560.0
                        if abs(vx) > 0.045 and t_now - last_switch_time > 0.55:
                            last_switch_time = t_now
                            switch_grabbed(1 if vx > 0 else -1)
                    else:
                        swipe_vel += vx * 1.3

                # 3) 仅在手掌静止且持续捏合 >= 6 帧时才抓取放大照片
                if raw_g == "pinch" and hand_is_steady and mode == "photos" and grabbed_idx == -1:
                    pinch_hold_frames += 1
                    if pinch_hold_frames >= 6:
                        pinch_hold_frames = 0
                        grabbed_idx = get_frontmost_photo()
                        grab_offset_x = 0.0
                else:
                    pinch_hold_frames = 0

                # 4) 剪刀手变雪橇飞走 / 张手照片墙 / 握拳圣诞树
                if votes >= 3:
                    if g == "victory" and votes >= 4 and hand_is_steady and t_now - last_mode_switch_t > 0.9:
                        last_mode_switch_t = t_now
                        start_finale_flyaway()
                    elif g == "open" and t_now - last_mode_switch_t > 0.45:
                        if grabbed_idx != -1:
                            grabbed_idx = -1
                            last_mode_switch_t = t_now
                        elif mode != "photos":
                            mode = "photos"
                            last_mode_switch_t = t_now
                    elif g == "fist" and t_now - last_mode_switch_t > 0.45:
                        if grabbed_idx != -1:
                            grabbed_idx = -1
                            last_mode_switch_t = t_now
                        elif mode != "tree":
                            mode = "tree"
                            last_mode_switch_t = t_now
        else:
            pinch_hold_frames = 0

        # ---- 状态推进 ----
        if phase == "sleigh_enter":
            sleigh_enter_p += dt * 0.20
            if sleigh_enter_p >= 1.0:
                sleigh_enter_p = 1.0
                phase = "sleigh_shatter"
                sleigh_shatter_p = 0.0
        elif phase == "sleigh_shatter":
            sleigh_shatter_p += dt * 0.85
            grow_p = min(1.0, grow_p + dt * 0.38)
            if sleigh_shatter_p >= 1.0:
                sleigh_shatter_p = 1.0
                phase = "growing"
        elif phase == "growing":
            grow_p += dt * 0.45
            if grow_p >= 1.0:
                grow_p = 1.0
                phase = "ready"
        elif phase == "finale_morph":
            finale_morph_p += dt * 0.52
            grow_p = max(0.0, 1.0 - finale_morph_p * 1.15)
            if finale_morph_p >= 1.0:
                finale_morph_p = 1.0
                grow_p = 0.0
                phase = "sleigh_flyaway"
                fly_away_p = 0.0
        elif phase == "sleigh_flyaway":
            fly_away_p += dt * 0.34
            if fly_away_p >= 1.0:
                fly_away_p = 1.0
                phase = "ended"
                tracker.stop()  # 谢幕结束，停止手势识别并关闭摄像头

        target_mix = 1.0 if mode == "photos" else 0.0
        photo_mix += (target_mix - photo_mix) * min(1.0, dt * 4.5)
        pm_ease = 1.0 - (1.0 - photo_mix) ** 3

        target_grab = 1.0 if grabbed_idx != -1 else 0.0
        grab_mix += (target_grab - grab_mix) * min(1.0, dt * 6.5)
        if not dragging:
            grab_offset_x *= 0.08 ** dt

        if not dragging and grabbed_idx == -1:
            target_rot_y += 0.0038 + swipe_vel
        swipe_vel *= 0.06 ** dt
        rot_y += (target_rot_y - rot_y) * min(1.0, dt * 7.0)
        rot_x += (target_rot_x - rot_x) * min(1.0, dt * 7.0)

        # ---- 1. 背景、星空、飘落发光雪花、流星与外围 3D 流光粒子 ----
        screen.blit(bg, (0, 0))
        for s in bg_stars:
            s[1] += s[3] * dt
            if s[1] > 1.02:
                s[1] = -0.02
                s[0] = random.random()
            sp = get_sprite(s[5], s[2])
            screen.blit(sp, (int(s[0] * W - sp.get_width() // 2), int(s[1] * H - sp.get_height() // 2)),
                        special_flags=pygame.BLEND_RGB_ADD)

        for fl in ambient_snow:
            fl[1] += fl[3] * dt
            fl[0] += math.sin(t_now * fl[5] + fl[6]) * fl[4] * dt
            if fl[1] > 1.04:
                fl[1] = -0.04
                fl[0] = random.random()
            sp = get_sprite("white", fl[2])
            screen.blit(sp, (int(fl[0] * W - sp.get_width() // 2), int(fl[1] * H - sp.get_height() // 2)),
                        special_flags=pygame.BLEND_RGB_ADD)

        if t_now >= next_meteor_t:
            shooting_stars.append([
                W * random.uniform(0.1, 0.55), H * random.uniform(0.05, 0.25),
                random.uniform(460, 720), random.uniform(140, 260),
                0.0, random.uniform(0.65, 1.05), random.uniform(70, 120)
            ])
            next_meteor_t = t_now + random.uniform(3.2, 7.2)

        for m in shooting_stars[:]:
            m[4] += dt
            m[0] += m[2] * dt
            m[1] += m[3] * dt
            if m[4] >= m[5]:
                shooting_stars.remove(m)
                continue
            mag = math.hypot(m[2], m[3]) or 1.0
            tx = m[0] - (m[2] / mag) * m[6]
            ty = m[1] - (m[3] / mag) * m[6]
            pygame.draw.line(screen, (165, 220, 255), (int(m[0]), int(m[1])), (int(tx), int(ty)), 2)
            sp = get_sprite("white", 12)
            screen.blit(sp, (int(m[0] - sp.get_width() // 2), int(m[1] - sp.get_height() // 2)),
                        special_flags=pygame.BLEND_RGB_ADD)

        for f in ambient_fireflies:
            ang = f["ang"] + t_now * f["spd"]
            fx = math.cos(ang) * f["rad"]
            fz = math.sin(ang) * f["rad"]
            fy = f["y"] + math.sin(t_now * f["bob_s"] + f["phase"]) * f["bob_a"]
            pr = project_pt(fx, fy, fz)
            if pr:
                sp = get_sprite(f["kind"], f["sz"] * pr[2] * 1.4)
                hw = sp.get_width() // 2
                screen.blit(sp, (int(pr[0]) - hw, int(pr[1]) - hw), special_flags=pygame.BLEND_RGB_ADD)

        # ---- 2. 圣诞雪橇缓慢优雅进场 / 炸裂成树 ----
        if phase in ("sleigh_enter", "sleigh_shatter"):
            p = min(1.0, sleigh_enter_p)
            ease = 2 * p * p if p < 0.5 else 1.0 - ((-2 * p + 2) ** 2) / 2.0
            bob = math.sin(p * math.pi * 3.0) * 14 * (1.0 - p * 0.5)
            cx = W * (-0.12 + ease * 0.62)
            cy = H * (0.72 - ease * 0.26) + bob
            shatter = sleigh_shatter_p if phase == "sleigh_shatter" else 0.0
            sc = (min(W, H) / 760.0) * (0.68 + 0.32 * ease)
            if phase == "sleigh_enter" and 0.02 < p < 0.96:
                for _ in range(2):
                    fly_trail.append([
                        cx - 80 * sc + random.uniform(-16, 16) * sc,
                        cy + 20 * sc + random.uniform(-12, 12) * sc,
                        random.uniform(-70, -25), random.uniform(8, 30),
                        0.0, random.uniform(0.7, 1.2), random.uniform(5, 10) * sc,
                        "gold" if random.random() < 0.55 else "ice"
                    ])
            for pt in sleigh_pts:
                if shatter > 0.96:
                    continue
                sx = cx + pt["lx"] * sc + shatter * shatter * pt["vx"]
                sy = cy + pt["ly"] * sc + shatter * shatter * pt["vy"]
                sp = get_sprite(pt["kind"], pt["size"] * sc * (1.0 - shatter * 0.5))
                screen.blit(sp, (int(sx - sp.get_width() // 2), int(sy - sp.get_height() // 2)),
                            special_flags=pygame.BLEND_RGB_ADD)

        # ---- 2.5 谢幕：圣诞树变回雪橇飞走 ----
        if phase == "finale_morph":
            ease = 1.0 - (1.0 - min(1.0, finale_morph_p)) ** 2.5
            sc = min(W, H) / 760.0
            cx, cy = W * 0.5, H * 0.46
            scatter = 1.0 - ease
            for pt in sleigh_pts:
                sx = cx + pt["lx"] * sc + scatter * scatter * pt["vx"] * 1.1
                sy = cy + pt["ly"] * sc + scatter * scatter * pt["vy"] * 1.1
                sp = get_sprite(pt["kind"], pt["size"] * sc * (0.6 + 0.5 * ease))
                screen.blit(sp, (int(sx - sp.get_width() // 2), int(sy - sp.get_height() // 2)),
                            special_flags=pygame.BLEND_RGB_ADD)
        elif phase == "sleigh_flyaway":
            p = min(1.0, fly_away_p)
            ease = p * p * (1.4 - 0.4 * p)
            cx = W * (0.5 + ease * 0.68)
            cy = H * (0.46 - ease * 0.58) - math.sin(p * math.tau) * 18
            sc = (min(W, H) / 760.0) * max(0.22, 1.0 - ease * 0.72)
            for _ in range(4):
                fly_trail.append([
                    cx - 70 * sc + random.uniform(-22, 22) * sc,
                    cy + 16 * sc + random.uniform(-16, 16) * sc,
                    random.uniform(-130, -45), random.uniform(15, 65),
                    0.0, random.uniform(0.8, 1.4), random.uniform(6, 14) * sc,
                    "gold" if random.random() < 0.55 else "ice"
                ])
            if p < 0.96:
                for pt in sleigh_pts:
                    sx = cx + pt["lx"] * sc
                    sy = cy + pt["ly"] * sc
                    sp = get_sprite(pt["kind"], pt["size"] * sc)
                    screen.blit(sp, (int(sx - sp.get_width() // 2), int(sy - sp.get_height() // 2)),
                                special_flags=pygame.BLEND_RGB_ADD)

        for tp in fly_trail[:]:
            tp[4] += dt
            tp[0] += tp[2] * dt
            tp[1] += tp[3] * dt
            if tp[4] >= tp[5]:
                fly_trail.remove(tp)
                continue
            sp = get_sprite(tp[7], tp[6] * (1.0 - tp[4] / tp[5]))
            screen.blit(sp, (int(tp[0] - sp.get_width() // 2), int(tp[1] - sp.get_height() // 2)),
                        special_flags=pygame.BLEND_RGB_ADD)

        if phase == "ended":
            m_txt = font_merry.render("Merry Christmas", True, (242, 248, 255))
            screen.blit(m_txt, m_txt.get_rect(center=(W // 2, int(H * 0.48))))

        # ---- 3. 3D 圣诞树粒子 (NumPy 批量投影加速) ----
        if grow_p > 0.01:
            mask = h_arr <= grow_p
            if np.any(mask):
                lg = np.minimum(1.0, (grow_p - h_arr[mask]) * 8.0)
                swirl = (1.0 - lg) * 1.4
                cs, ss = np.cos(swirl), np.sin(swirl)
                px = bx[mask] * cs - bz[mask] * ss
                pz = bx[mask] * ss + bz[mask] * cs
                py = by[mask] + (1.0 - lg) * 26.0

                if photo_mix > 0.002:
                    scatter = ~p_keep[mask]
                    px[scatter] += (ex_x[mask][scatter] - px[scatter]) * pm_ease
                    py[scatter] += (ex_y[mask][scatter] - py[scatter]) * pm_ease
                    pz[scatter] += (ex_z[mask][scatter] - pz[scatter]) * pm_ease

                cy_r, sy_r = math.cos(rot_y), math.sin(rot_y)
                x1 = px * cy_r - pz * sy_r
                z1 = px * sy_r + pz * cy_r
                cx_r, sx_r = math.cos(rot_x), math.sin(rot_x)
                y2 = py * cx_r - z1 * sx_r
                z2 = py * sx_r + z1 * cx_r

                fov = min(W, H) * 0.78
                denom = 660.0 + z2
                valid = denom > 25.0
                sc = fov / denom[valid]
                sx_arr = (W * 0.5 + x1[valid] * sc).astype(np.int32)
                sy_arr = (H * 0.43 + y2[valid] * sc).astype(np.int32)
                sz_arr = p_sizes[mask][valid] * sc
                idxs = np.flatnonzero(mask)[valid]

                for k in range(len(idxs)):
                    sp = get_sprite(p_kinds[idxs[k]], sz_arr[k])
                    hw = sp.get_width() // 2
                    screen.blit(sp, (int(sx_arr[k]) - hw, int(sy_arr[k]) - hw), special_flags=pygame.BLEND_RGB_ADD)

        # ---- 4. 冰蓝螺旋光带 ----
        if grow_p > 0.02:
            segs = 180
            max_seg = int(segs * grow_p)
            pts2d = []
            for i in range(max_seg + 1):
                u = i / segs
                if photo_mix > 0.15 and u > 0.30:
                    break
                ang = u * math.tau * SPIRAL_TURNS - t_now * 0.65
                rad = (1.0 - u) * (TREE_MAX_RADIUS + 14.0) + 3.0
                yy = TREE_BASE_Y - u * TREE_HEIGHT
                pr = project_pt(math.cos(ang) * rad, yy, math.sin(ang) * rad)
                if pr:
                    pts2d.append((int(pr[0]), int(pr[1])))
            if len(pts2d) >= 2:
                pygame.draw.lines(screen, (60, 130, 235), False, pts2d, 5)
                pygame.draw.lines(screen, (150, 212, 255), False, pts2d, 2)
                pygame.draw.lines(screen, (240, 250, 255), False, pts2d, 1)

        # ---- 5. 底部发光 3D 礼盒 ----
        if grow_p > 0.1:
            for gx, gy, gz, gkind, gsz in gift_pts:
                pr = project_pt(gx, gy, gz)
                if pr:
                    sp = get_sprite(gkind, gsz * pr[2])
                    hw = sp.get_width() // 2
                    screen.blit(sp, (int(pr[0]) - hw, int(pr[1]) - hw), special_flags=pygame.BLEND_RGB_ADD)

        # ---- 6. 树顶十字星芒 ----
        star_vis = max(0.0, (grow_p - 0.88) / 0.12) * (1.0 - photo_mix)
        if star_vis > 0.02:
            pr = project_pt(0, TREE_TOP_Y - 12, 0)
            if pr:
                sx, sy, sc = int(pr[0]), int(pr[1]), pr[2] * star_vis
                pulse = 0.9 + 0.1 * math.sin(t_now * 4.2)
                sp = get_sprite("white", 46 * sc * pulse)
                screen.blit(sp, (sx - sp.get_width() // 2, sy - sp.get_height() // 2), special_flags=pygame.BLEND_RGB_ADD)
                L = int(42 * sc * pulse)
                pygame.draw.line(screen, (235, 248, 255), (sx - L, sy), (sx + L, sy), 2)
                pygame.draw.line(screen, (235, 248, 255), (sx, sy - int(L * 1.15)), (sx, sy + int(L * 1.15)), 2)

        # ---- 7. 3D 悬浮照片墙 + 捏合抓取放大 ----
        rendered_card_rects = []
        if photo_mix > 0.02:
            proj_cards = []
            for i, c in enumerate(photo_cards):
                x = c["sx"] + (c["tx"] - c["sx"]) * pm_ease
                y = c["sy"] + (c["ty"] - c["sy"]) * pm_ease + math.sin(t_now * 1.8 + c["phase"]) * 6 * pm_ease
                z = c["sz"] + (c["tz"] - c["sz"]) * pm_ease
                pr = project_pt(x, y, z)
                if pr:
                    proj_cards.append((pr[3], i, c, pr))
            proj_cards.sort(key=lambda item: item[0], reverse=True)

            grabbed_item = None
            for _, i, c, pr in proj_cards:
                if i == grabbed_idx:
                    grabbed_item = (i, c, pr)
                    continue
                cw = max(24, int(110 * pr[2] * (0.25 + 0.75 * pm_ease)))
                ch = max(30, int(138 * pr[2] * (0.25 + 0.75 * pm_ease)))
                pad = max(3, cw // 18)
                rect = pygame.Rect(int(pr[0] - cw // 2), int(pr[1] - ch // 2), cw, ch)
                frame_rect = pygame.Rect(rect.x - pad, rect.y - pad, cw + pad * 2, ch + int(pad * 2.4))
                pygame.draw.rect(screen, (240, 248, 255), frame_rect, border_radius=4)
                scaled = pygame.transform.smoothscale(c["surf"], (cw, ch))
                if grab_mix > 0.05:
                    scaled.set_alpha(int(255 * (1.0 - grab_mix * 0.6)))
                screen.blit(scaled, rect.topleft)
                rendered_card_rects.append((i, frame_rect))

            if grabbed_item is not None:
                i, c, pr = grabbed_item
                ge = 1.0 - (1.0 - grab_mix) ** 3
                bw = 110 * pr[2] * (0.25 + 0.75 * pm_ease)
                bh = 138 * pr[2] * (0.25 + 0.75 * pm_ease)
                zh = min(H * 0.56, 390)
                zw = zh * (240 / 300)
                cw = int(bw + (zw - bw) * ge)
                ch = int(bh + (zh - bh) * ge)
                cx = int(pr[0] + (W * 0.5 + grab_offset_x - pr[0]) * ge)
                cy = int(pr[1] + (H * 0.45 - pr[1]) * ge)
                pad = max(6, cw // 20)
                frame_rect = pygame.Rect(cx - cw // 2 - pad, cy - ch // 2 - pad, cw + pad * 2, ch + int(pad * 2.4))
                pygame.draw.rect(screen, (140, 205, 255), frame_rect.inflate(8, 8), 3, border_radius=8)
                pygame.draw.rect(screen, (248, 252, 255), frame_rect, border_radius=6)
                scaled = pygame.transform.smoothscale(c["surf"], (cw, ch))
                screen.blit(scaled, (cx - cw // 2, cy - ch // 2))
                rendered_card_rects.append((i, frame_rect))

        # ---- 8. Merry Christmas 发光手写体 ----
        if grow_p > 0.25:
            pr_txt = project_pt(0, TREE_BASE_Y + 72, 0)
            ty = min(H - 86, int(pr_txt[1])) if pr_txt else int(H * 0.8)
            glow_txt = font_merry.render("Merry Christmas", True, (110, 180, 255))
            main_txt = font_merry.render("Merry Christmas", True, (242, 248, 255))
            screen.blit(glow_txt, glow_txt.get_rect(center=(W // 2 + 2, ty + 2)))
            screen.blit(main_txt, main_txt.get_rect(center=(W // 2, ty)))

        pygame.display.flip()

    tracker.stop()
    pygame.quit()


if __name__ == "__main__":
    main()
