#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import glob
import time
import json
import shutil
import struct
import threading
import subprocess
from pathlib import Path
from datetime import datetime

import cv2
import numpy as np

try:
    cv2.setLogLevel(0)
except Exception:
    pass
try:
    import cv2.utils.logging as cvlog
    cvlog.setLogLevel(cvlog.LOG_LEVEL_SILENT)
except Exception:
    pass

try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_OK = True
except Exception:
    PIL_OK = False

IS_WIN = (os.name == "nt")

BASE_DIR = Path.home() / "CyberCAM_Data"
PHOTO_DIR = BASE_DIR / "photos"
VIDEO_DIR = BASE_DIR / "videos"
CFG_FILE = BASE_DIR / "settings.json"

for d in (PHOTO_DIR, VIDEO_DIR):
    d.mkdir(parents=True, exist_ok=True)

ENCODER_ACTIONS = [
    ("无", "none"),
    ("数字变焦", "zoom"),
    ("曝光", "exposure"),
    ("增益", "gain"),
    ("对焦", "focus"),
]

BUTTON_ACTIONS = [
    ("无", "none"),
    ("拍照", "photo"),
    ("录像", "record"),
    ("切换模式", "mode"),
    ("回放", "playback"),
    ("变焦+", "zoom_inc"),
    ("变焦-", "zoom_dec"),
    ("峰值对焦", "peak"),
    ("斑马纹", "zebra"),
    ("直方图", "hist"),
    ("三分网格", "grid"),
    ("切换摄像头", "next_cam"),
]

DEFAULT_CFG = {
    "cam_index": 0,
    "source_type": "auto",  # auto / camera / synthetic

    "width": 1280,
    "height": 720,
    "fps": 30,
    "pix_fmt": "MJPG",
    "preview_w": 960 if IS_WIN else 640,
    "preview_h": 540 if IS_WIN else 480,
    "jpeg_quality": 95,

    "rec_width": 1920,
    "rec_height": 1080,
    "rec_fps": 30,
    "rec_bitrate_kbps": 16000,
    "rec_gop": 30,
    "rec_codec": "auto",
    "rec_preset": "veryfast",

    "audio_enable": False,
    "audio_device": "plughw:0,0",

    "exposure_auto": 1,
    "exposure_absolute": 100,
    "exposure_compensation": 0,
    "gain": 1.0,
    "white_balance_auto": 1,
    "white_balance_temp": 5600,
    "brightness": 0,
    "contrast": 50,
    "saturation": 50,
    "sharpness": 128,
    "power_line": 1,
    "denoise_3d": 0,
    "hdr": 0,
    "focus_auto": 1,
    "focus_absolute": 100,

    "sw_sharp": 0.0,
    "sw_denoise": 0,
    "sw_contrast": 1.0,
    "sw_brightness": 0,
    "sw_saturation": 1.0,
    "gamma": 1.0,
    "digital_zoom": 1.0,
    "rotate": 0,
    "flip_h": 0,
    "flip_v": 0,
    "self_timer": 0,

    # 显示项（可持久化）
    "show_status_bar": 1,
    "show_param_osd": 1,
    "show_rec_osd": 1,
    "show_timestamp": 1,
    "show_hist": 1,
    "show_peak": 0,
    "show_zebra": 0,
    "show_grid": 1,
    "show_false_color": 0,
    "show_center_cross": 0,
    "show_safe_area": 0,
    "show_level_line": 0,
    "zebra_threshold": 245,
    "apply_v4l2_controls": True,

    # 自定义外设
    "periph_encoder_enable": 1,
    "periph_encoder_device": "/dev/input/event0",
    "periph_encoder_action": "zoom",
    "periph_encoder_step": 0.1,
    "periph_encoder_invert": 0,

    "periph_btn1_action": "photo",
    "periph_btn2_action": "record",
    "periph_btn3_action": "mode",
    "periph_btn4_action": "playback",
    "periph_btn1_code": 256,
    "periph_btn2_code": 257,
    "periph_btn3_code": 258,
    "periph_btn4_code": 259,
}

ACTION_LABEL = {v: k for k, v in BUTTON_ACTIONS}
ENCODER_LABEL = {v: k for k, v in ENCODER_ACTIONS}


def load_cfg():
    cfg = DEFAULT_CFG.copy()
    if CFG_FILE.exists():
        try:
            with open(CFG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                cfg.update(data)
        except Exception as e:
            print("配置读取失败，使用默认:", e)

    for k in ("rtsp_url", "rtsp_tcp", "video_file"):
        cfg.pop(k, None)

    # 清理非法值
    cfg["width"] = max(320, min(3840, int(cfg.get("width", 1280))))
    cfg["height"] = max(240, min(2160, int(cfg.get("height", 720))))
    cfg["fps"] = max(1, min(120, int(cfg.get("fps", 30))))
    cfg["rec_width"] = max(320, min(3840, int(cfg.get("rec_width", 1920))))
    cfg["rec_height"] = max(240, min(2160, int(cfg.get("rec_height", 1080))))
    cfg["rec_fps"] = max(1, min(120, int(cfg.get("rec_fps", 30))))
    cfg["rec_bitrate_kbps"] = max(1000, min(100000, int(cfg.get("rec_bitrate_kbps", 16000))))
    cfg["rec_gop"] = max(1, min(240, int(cfg.get("rec_gop", 30))))
    cfg["jpeg_quality"] = max(50, min(100, int(cfg.get("jpeg_quality", 95))))
    cfg["digital_zoom"] = max(1.0, min(4.0, float(cfg.get("digital_zoom", 1.0))))
    cfg["gamma"] = max(0.3, min(3.0, float(cfg.get("gamma", 1.0))))
    cfg["periph_encoder_step"] = max(0.01, min(2.0, float(cfg.get("periph_encoder_step", 0.1))))

    if cfg.get("source_type") not in ("auto", "camera", "synthetic"):
        cfg["source_type"] = "auto"
    if cfg.get("periph_encoder_action") not in [v for _, v in ENCODER_ACTIONS]:
        cfg["periph_encoder_action"] = "zoom"
    for i in range(1, 5):
        k = f"periph_btn{i}_action"
        if cfg.get(k) not in [v for _, v in BUTTON_ACTIONS]:
            cfg[k] = "none"
    return cfg


def save_cfg(cfg):
    try:
        with open(CFG_FILE, "w", encoding="utf-8") as f:
            json.dump(cfg, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print("配置保存失败:", e)


CFG = load_cfg()

FFMPEG = shutil.which("ffmpeg")
_ENC_CACHE = None


def get_encoders():
    global _ENC_CACHE
    if _ENC_CACHE is not None:
        return _ENC_CACHE
    _ENC_CACHE = set()
    if not FFMPEG:
        return _ENC_CACHE
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-encoders"],
            stderr=subprocess.DEVNULL
        ).decode(errors="ignore")
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].startswith(("V", "A", "S")):
                _ENC_CACHE.add(parts[1])
    except Exception:
        pass
    return _ENC_CACHE


def choose_encoder(cfg):
    if not FFMPEG:
        return None
    avail = get_encoders()
    user = cfg.get("rec_codec", "auto")
    if user != "auto" and user in avail:
        return user
    if IS_WIN:
        order = ["libx264", "libx265", "mjpeg"]
    else:
        order = ["h264_v4l2m2m", "h264_v4l2", "hevc_v4l2m2m", "libx264", "libx265"]
    for e in order:
        if e in avail:
            return e
    return "libx264" if "libx264" in avail else None


def v4l2_ctrl(dev, ctrl, value):
    if not shutil.which("v4l2-ctl"):
        return False
    try:
        subprocess.run(
            ["v4l2-ctl", "-d", dev, "-c", f"{ctrl}={value}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2
        )
        return True
    except Exception:
        return False


def apply_camera_controls(cap, cfg, msg_cb=None):
    if cap is None:
        return
    if IS_WIN:
        try:
            cap.set(cv2.CAP_PROP_BRIGHTNESS, cfg["brightness"])
            cap.set(cv2.CAP_PROP_CONTRAST, cfg["contrast"])
            cap.set(cv2.CAP_PROP_SATURATION, cfg["saturation"])
            cap.set(cv2.CAP_PROP_SHARPNESS, cfg["sharpness"])
        except Exception:
            pass
        return

    if not cfg.get("apply_v4l2_controls", True):
        return

    dev = f"/dev/video{cfg['cam_index']}"
    mapping = [
        ("exposure_auto", "exposure_auto"),
        ("exposure_absolute", "exposure_absolute"),
        ("exposure_compensation", "exposure_compensation"),
        ("gain", "gain"),
        ("white_balance_auto", "white_balance_automatic"),
        ("white_balance_temp", "white_balance_temperature"),
        ("sharpness", "sharpness"),
        ("brightness", "brightness"),
        ("contrast", "contrast"),
        ("saturation", "saturation"),
        ("power_line", "power_line_frequency"),
        ("denoise_3d", "3dnr"),
        ("hdr", "hdr"),
        ("focus_auto", "focus_automatic_continuous"),
        ("focus_absolute", "focus_absolute"),
    ]
    failed = []
    for key, ctrl in mapping:
        val = cfg.get(key)
        if val is None:
            continue
        ok = v4l2_ctrl(dev, ctrl, val)
        if not ok:
            failed.append(ctrl)
    if failed and msg_cb:
        msg_cb("部分硬件参数不支持: " + ",".join(failed[:4]))


def apply_post(img, cfg):
    out = img

    if cfg["flip_h"]:
        out = cv2.flip(out, 1)
    if cfg["flip_v"]:
        out = cv2.flip(out, 0)

    if cfg["rotate"] == 90:
        out = cv2.rotate(out, cv2.ROTATE_90_CLOCKWISE)
    elif cfg["rotate"] == 180:
        out = cv2.rotate(out, cv2.ROTATE_180)
    elif cfg["rotate"] == 270:
        out = cv2.rotate(out, cv2.ROTATE_90_COUNTERCLOCKWISE)

    if cfg["digital_zoom"] > 1.01:
        h, w = out.shape[:2]
        z = float(cfg["digital_zoom"])
        nw, nh = max(2, int(w / z)), max(2, int(h / z))
        x0 = (w - nw) // 2
        y0 = (h - nh) // 2
        out = out[y0:y0 + nh, x0:x0 + nw]
        out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)

    if cfg["sw_denoise"] > 0:
        k = int(cfg["sw_denoise"])
        if k % 2 == 0:
            k += 1
        if k >= 3:
            out = cv2.GaussianBlur(out, (k, k), 0)

    if abs(cfg["sw_sharp"]) > 0.01:
        blur = cv2.GaussianBlur(out, (0, 0), 2)
        out = cv2.addWeighted(out, 1.0 + cfg["sw_sharp"], blur, -cfg["sw_sharp"], 0)

    if abs(cfg["sw_contrast"] - 1.0) > 0.01 or cfg["sw_brightness"] != 0:
        out = cv2.convertScaleAbs(out, alpha=cfg["sw_contrast"], beta=cfg["sw_brightness"])

    if abs(cfg["sw_saturation"] - 1.0) > 0.01:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * cfg["sw_saturation"], 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    if abs(cfg["gamma"] - 1.0) > 0.01:
        inv = 1.0 / max(0.1, float(cfg["gamma"]))
        table = np.array([((i / 255.0) ** inv) * 255 for i in range(256)], dtype=np.uint8)
        out = cv2.LUT(out, table)

    if int(cfg.get("show_false_color", 0)):
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        out = cv2.applyColorMap(gray, cv2.COLORMAP_JET)

    return out


def read_battery():
    if IS_WIN:
        return "PC"
    base = "/sys/class/power_supply"
    if os.path.exists(base):
        for d in os.listdir(base):
            cap = os.path.join(base, d, "capacity")
            if os.path.exists(cap):
                try:
                    return open(cap).read().strip() + "%"
                except Exception:
                    pass
    return "--"


class ChineseRenderer:
    def __init__(self):
        self.font_path = None
        self.font_cache = {}
        self.text_cache = {}

        candidates = []
        if IS_WIN:
            candidates += [
                "C:/Windows/Fonts/msyh.ttc",
                "C:/Windows/Fonts/msyhbd.ttc",
                "C:/Windows/Fonts/simhei.ttf",
                "C:/Windows/Fonts/simsun.ttc",
            ]
        candidates += [
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        ]

        for p in candidates:
            if os.path.exists(p):
                self.font_path = p
                break
        if PIL_OK and self.font_path is None:
            print("警告：未找到中文字体，请安装 fonts-wqy-zenhei。")

    def _get_font(self, size):
        if not PIL_OK or self.font_path is None:
            return None
        key = (self.font_path, size)
        if key not in self.font_cache:
            try:
                self.font_cache[key] = ImageFont.truetype(self.font_path, size)
            except Exception:
                try:
                    self.font_cache[key] = ImageFont.truetype(self.font_path, size, index=0)
                except Exception:
                    self.font_cache[key] = None
        return self.font_cache[key]

    def _render_text(self, text, size, color_bgr):
        key = (text, size, tuple(color_bgr))
        if key in self.text_cache:
            return self.text_cache[key]

        font = self._get_font(size)
        if font is None:
            self.text_cache[key] = None
            return None

        try:
            dummy = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
            draw = ImageDraw.Draw(dummy)
            try:
                bbox = draw.textbbox((0, 0), text, font=font)
                w = max(1, bbox[2] - bbox[0] + 4)
                h = max(1, bbox[3] - bbox[1] + 4)
                offset = (2 - bbox[0], 2 - bbox[1])
            except Exception:
                tw, th = font.getsize(text)
                w = max(1, tw + 4)
                h = max(1, th + 4)
                offset = (2, 2)

            img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
            d = ImageDraw.Draw(img)
            b, g, r = color_bgr
            d.text(offset, text, font=font, fill=(r, g, b, 255))
            arr = np.array(img)
            bgr = arr[:, :, [2, 1, 0]].copy()
            alpha = arr[:, :, 3].astype(np.float32) / 255.0
            alpha = alpha[..., None]
            item = (bgr, alpha)
            if len(self.text_cache) > 1500:
                self.text_cache.clear()
            self.text_cache[key] = item
            return item
        except Exception:
            self.text_cache[key] = None
            return None

    def draw(self, img, text, x, y, size=18, color_bgr=(255, 255, 255)):
        item = self._render_text(text, size, color_bgr)
        if item is None:
            ascii_text = text.encode("ascii", "ignore").decode()
            cv2.putText(img, ascii_text, (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color_bgr, 1, cv2.LINE_AA)
            return size
        bgr, alpha = item
        h, w = bgr.shape[:2]
        H, W = img.shape[:2]
        x = max(0, min(W - w, int(x)))
        y = max(0, min(H - h, int(y)))
        if w <= 0 or h <= 0:
            return size
        roi = img[y:y + h, x:x + w].astype(np.float32)
        out = bgr.astype(np.float32) * alpha + roi * (1.0 - alpha)
        img[y:y + h, x:x + w] = out.astype(np.uint8)
        return size

    def size(self, text, size=18):
        item = self._render_text(text, size, (255, 255, 255))
        if item is None:
            return len(text) * size // 2, size
        h, w = item[0].shape[:2]
        return w, h


CN = ChineseRenderer()


class Recorder:
    def __init__(self, cfg):
        self.cfg = cfg
        self.proc = None
        self.writer = None
        self.filepath = None
        self.recording = False
        self.mode = None

    def start(self):
        if self.recording:
            return False, "已经在录像中"
        cfg = self.cfg
        w = max(2, int(cfg["rec_width"]) // 2 * 2)
        h = max(2, int(cfg["rec_height"]) // 2 * 2)
        fps = max(1, int(cfg["rec_fps"]))
        br = max(1000, int(cfg["rec_bitrate_kbps"]))
        gop = max(1, int(cfg["rec_gop"]))
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filepath = VIDEO_DIR / f"VID_{ts}.mp4"

        if FFMPEG:
            enc = choose_encoder(cfg)
            if enc:
                cmd = [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "bgr24",
                    "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"
                ]
                audio_on = (not IS_WIN) and cfg.get("audio_enable") and cfg.get("audio_device")
                if audio_on:
                    cmd += ["-f", "alsa", "-ac", "1", "-ar", "48000", "-i", cfg["audio_device"]]
                cmd += ["-c:v", enc]
                if enc == "libx264":
                    cmd += ["-preset", cfg.get("rec_preset", "veryfast"), "-tune", "zerolatency"]
                elif enc == "libx265":
                    cmd += ["-preset", cfg.get("rec_preset", "veryfast"), "-x265-params", "log-level=error"]
                cmd += ["-b:v", f"{br}k", "-g", str(gop), "-pix_fmt", "yuv420p"]
                if audio_on:
                    cmd += ["-c:a", "aac", "-b:a", "128k"]
                cmd += ["-movflags", "+faststart", str(self.filepath)]
                try:
                    self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    self.mode = "ffmpeg"
                    self.recording = True
                    return True, f"开始录像：{self.filepath.name} [{enc}]"
                except Exception as e:
                    print("ffmpeg failed:", e)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(self.filepath), fourcc, fps, (w, h))
        if not writer.isOpened():
            return False, "录像启动失败：编码器不可用"
        self.writer = writer
        self.mode = "cv"
        self.recording = True
        return True, f"开始录像：{self.filepath.name} [mp4v回退]"

    def write(self, frame):
        if not self.recording:
            return
        cfg = self.cfg
        w = max(2, int(cfg["rec_width"]) // 2 * 2)
        h = max(2, int(cfg["rec_height"]) // 2 * 2)
        if frame.shape[1] != w or frame.shape[0] != h:
            frame = cv2.resize(frame, (w, h))
        if self.mode == "ffmpeg" and self.proc and self.proc.stdin:
            try:
                self.proc.stdin.write(frame.tobytes())
            except Exception:
                self.stop()
        elif self.mode == "cv" and self.writer:
            self.writer.write(frame)

    def stop(self):
        if not self.recording:
            return False, "当前没有录像"
        self.recording = False
        if self.mode == "ffmpeg" and self.proc:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None
        elif self.mode == "cv" and self.writer:
            self.writer.release()
            self.writer = None
        self.mode = None
        name = self.filepath.name if self.filepath else ""
        return True, f"录像已保存：{name}"


class CyberCamTouchApp:
    def __init__(self):
        self.cfg = CFG
        self.recorder = Recorder(self.cfg)
        self.cap = None
        self.source_kind = "none"
        self.running = True
        self.mode = "photo"

        self.last_msg = ""
        self.last_msg_time = 0
        self.actual_w = 0
        self.actual_h = 0
        self.actual_fps = 0.0
        self.loop_fps = 0.0
        self.fps_count = 0
        self.fps_t0 = time.time()
        self.battery = read_battery()
        self.bat_t = 0

        self.ui_buttons = []
        self.settings_index = 0
        self.settings_page = 0
        self.playback_index = 0
        self.playback_image = None
        self.playback_caption = ""
        self.pending_photo = False
        self.photo_deadline = 0
        self.photo_countdown = 0

        self.synth_bg = None
        self.synth_bg_size = None

        self.camera_cache = []
        self.last_scan_t = 0
        self.camera_name = ""
        self.supported_note = ""

        self.W = int(self.cfg["preview_w"])
        self.H = int(self.cfg["preview_h"])
        self.panel_w = max(130, int(self.W * 0.20))
        self.main_w = self.W - self.panel_w

        self.zoom_slider_rect = None
        self.dragging_zoom = False
        self.evdev_fmt = None
        self.evdev_thread_started = False

    def set_msg(self, msg):
        self.last_msg = str(msg)
        self.last_msg_time = time.time()
        print(msg)

    # ================= 摄像头检测 =================
    def _linux_cam_name(self, path):
        try:
            out = subprocess.check_output(
                ["v4l2-ctl", "-d", path, "--info"],
                stderr=subprocess.DEVNULL, timeout=2
            ).decode(errors="ignore")
            for line in out.splitlines():
                if "Card type" in line:
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
        return path

    def scan_cameras(self, quiet=False):
        found = []
        if IS_WIN:
            for idx in range(0, 4):
                c = None
                try:
                    c = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                    if c.isOpened():
                        found.append({"index": idx, "path": str(idx), "name": f"Windows摄像头 #{idx}"})
                except Exception:
                    pass
                finally:
                    if c:
                        c.release()
        else:
            for path in sorted(glob.glob("/dev/video*")):
                m = re.search(r"(\d+)$", path)
                if not m:
                    continue
                idx = int(m.group(1))
                found.append({"index": idx, "path": path, "name": self._linux_cam_name(path)})

        self.camera_cache = found
        self.last_scan_t = time.time()
        if not quiet:
            if found:
                txt = "发现摄像头: " + " | ".join(f"{c['index']}:{c['name']}" for c in found[:4])
            else:
                txt = "未发现摄像头，使用合成测试画面"
            self.set_msg(txt)
        return found

    def probe_camera_index(self, idx):
        idx = max(0, min(15, int(idx)))
        apis = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if IS_WIN else [cv2.CAP_V4L2, cv2.CAP_ANY]
        for api in apis:
            c = None
            try:
                c = cv2.VideoCapture(idx, api)
                if not c.isOpened():
                    c.release()
                    continue

                fourcc = cv2.VideoWriter_fourcc(*str(self.cfg.get("pix_fmt", "MJPG")).upper())
                c.set(cv2.CAP_PROP_FOURCC, fourcc)
                c.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.cfg["width"]))
                c.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.cfg["height"]))
                c.set(cv2.CAP_PROP_FPS, int(self.cfg["fps"]))
                try:
                    c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass

                aw = int(c.get(cv2.CAP_PROP_FRAME_WIDTH)) or int(self.cfg["width"])
                ah = int(c.get(cv2.CAP_PROP_FRAME_HEIGHT)) or int(self.cfg["height"])
                afps = c.get(cv2.CAP_PROP_FPS)
                afps = float(afps) if afps and afps > 0 else float(self.cfg["fps"])

                # 尝试抓一帧验证是否真是采集节点
                ok, frame = c.read()
                if not ok or frame is None:
                    c.release()
                    continue

                self.cap = c
                self.source_kind = "camera"
                self.actual_w = frame.shape[1]
                self.actual_h = frame.shape[0]
                self.actual_fps = afps
                self.supported_note = ""
                if self.actual_w != int(self.cfg["width"]) or self.actual_h != int(self.cfg["height"]):
                    self.supported_note = f"请求{self.cfg['width']}x{self.cfg['height']} 实际{self.actual_w}x{self.actual_h}"
                    self.set_msg("摄像头不支持所设分辨率，已使用实际值：" + self.supported_note)
                elif int(round(self.actual_fps)) != int(self.cfg["fps"]):
                    self.supported_note = f"请求{self.cfg['fps']}帧 实际{self.actual_fps:.0f}帧"
                    self.set_msg("摄像头不支持所设帧率，已使用实际值：" + self.supported_note)

                if IS_WIN:
                    self.camera_name = f"Windows摄像头 #{idx}"
                else:
                    self.camera_name = self._linux_cam_name(f"/dev/video{idx}")
                if not IS_WIN:
                    apply_camera_controls(self.cap, self.cfg, self.set_msg)
                return True
            except Exception:
                if c:
                    c.release()
        return False

    def open_source(self):
        self.source_kind = "none"
        if self.cap:
            self.cap.release()
            self.cap = None

        src = self.cfg.get("source_type", "auto")

        if src in ("auto", "camera"):
            now = time.time()
            if not self.camera_cache or now - self.last_scan_t > 3:
                self.scan_cameras(quiet=True)

            tried = []
            # 优先上次索引
            candidates = [int(self.cfg["cam_index"])]
            for c in self.camera_cache:
                if c["index"] not in candidates:
                    candidates.append(c["index"])

            for idx in candidates:
                tried.append(idx)
                if self.probe_camera_index(idx):
                    self.cfg["cam_index"] = idx
                    save_cfg(self.cfg)
                    return True
                if IS_WIN and idx == 0:
                    # Windows没摄像头时不要重复暴力扫描
                    break

            self.camera_name = "无"
            self.set_msg("摄像头不可用，已切换合成测试画面")
            if src == "camera":
                # 仍然给测试画面，方便调UI，不会卡死
                pass

        # 合成测试画面
        self.source_kind = "synthetic"
        self.actual_w = int(self.cfg["width"])
        self.actual_h = int(self.cfg["height"])
        self.actual_fps = float(self.cfg["fps"])
        self.camera_name = "合成测试"
        return True

    def _get_synth_bg(self, w, h):
        if self.synth_bg is not None and self.synth_bg_size == (w, h):
            return self.synth_bg
        x = np.linspace(0, 255, w, dtype=np.uint8)
        y = np.linspace(0, 255, h, dtype=np.uint8)
        gx, gy = np.meshgrid(x, y)
        bg = np.zeros((h, w, 3), dtype=np.uint8)
        bg[:, :, 0] = gx
        bg[:, :, 1] = gy
        bg[:, :, 2] = ((gx.astype(np.int16) + gy.astype(np.int16)) // 2).astype(np.uint8)
        self.synth_bg = bg
        self.synth_bg_size = (w, h)
        return bg

    def _synthetic_frame(self):
        w, h = 640, 360
        frame = self._get_synth_bg(w, h).copy()
        t = time.time()
        bar_x = int((t * 120) % w)
        cv2.rectangle(frame, (bar_x, 0), (min(bar_x + 36, w - 1), h - 1), (255, 255, 255), -1)
        cx, cy = w // 2, h // 2
        for r in range(30, min(w, h) // 2, 36):
            cv2.circle(frame, (cx, cy), r, (0, 255, 0), 1)
        for i in range(-4, 5):
            cv2.line(frame, (cx + i * 26, max(0, cy - 120)), (cx + i * 26, min(h - 1, cy + 120)), (200, 200, 200), 1)
            cv2.line(frame, (max(0, cx - 160), cy + i * 26), (min(w - 1, cx + 160), cy + i * 26), (200, 200, 200), 1)
        cv2.rectangle(frame, (16, 16), (160, 84), (255, 255, 255), -1)
        cv2.rectangle(frame, (16, h - 84), (160, h - 16), (12, 12, 12), -1)
        noise = np.random.randint(0, 8, frame.shape, dtype=np.uint8)
        return True, cv2.add(frame, noise)

    def read_source_frame(self):
        if self.source_kind == "synthetic":
            return self._synthetic_frame()
        if self.source_kind == "camera" and self.cap:
            ret, frame = self.cap.read()
            if ret and frame is not None:
                return True, frame
            self.set_msg("摄像头读帧失败，尝试重连")
            self.open_source()
            return False, None
        return False, None

    # ================= 操作与文件 =================
    def take_photo(self, frame):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = PHOTO_DIR / f"IMG_{ts}.jpg"
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, int(self.cfg["jpeg_quality"])])
        if not ok:
            self.set_msg("照片编码失败")
            return
        try:
            path.write_bytes(buf.tobytes())
            self.set_msg(f"拍照成功：{path.name}")
        except Exception as e:
            self.set_msg(f"照片保存失败：{e}")

    def toggle_record(self):
        if self.recorder.recording:
            _, msg = self.recorder.stop()
            self.set_msg(msg)
        else:
            _, msg = self.recorder.start()
            self.set_msg(msg)

    def all_files(self):
        files = []
        for d in (PHOTO_DIR, VIDEO_DIR):
            if d.exists():
                for p in d.iterdir():
                    if p.is_file():
                        files.append(p)
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return files

    def load_playback_item(self):
        files = self.all_files()
        if not files:
            self.playback_image = None
            self.playback_caption = "没有照片或录像"
            return
        self.playback_index = max(0, min(self.playback_index, len(files) - 1))
        p = files[self.playback_index]
        size_kb = p.stat().st_size / 1024.0
        dt = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        self.playback_caption = f"{p.name}  {size_kb:.1f}KB  {dt}"
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
            self.playback_image = cv2.imread(str(p))
        elif p.suffix.lower() in (".mp4", ".avi", ".mkv", ".mov"):
            cap = cv2.VideoCapture(str(p))
            ok, img = cap.read()
            cap.release()
            self.playback_image = img if ok else None
        else:
            self.playback_image = None

    def playback_next(self, delta):
        files = self.all_files()
        if not files:
            self.set_msg("没有可回放文件")
            return
        self.playback_index = (self.playback_index + delta) % len(files)
        self.load_playback_item()

    def playback_play(self):
        files = self.all_files()
        if not files:
            self.set_msg("没有可播放文件")
            return
        p = files[self.playback_index]
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp"):
            self.set_msg(f"当前是照片：{p.name}")
            return
        if shutil.which("ffplay"):
            subprocess.Popen(["ffplay", "-autoexit", "-loglevel", "error", str(p)],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif IS_WIN:
            try:
                os.startfile(str(p))
            except Exception as e:
                self.set_msg(f"打开失败：{e}")
                return
        elif shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", str(p)])
        else:
            self.set_msg("没有可用播放器")
            return
        self.set_msg(f"播放：{p.name}")

    def playback_delete(self):
        files = self.all_files()
        if not files:
            self.set_msg("没有可删除文件")
            return
        p = files[self.playback_index]
        try:
            p.unlink()
            self.set_msg(f"已删除：{p.name}")
        except Exception as e:
            self.set_msg(f"删除失败：{e}")
            return
        self.playback_index = max(0, self.playback_index - 1)
        self.load_playback_item()

    # ================= 参数项 =================
    def setting_items(self):
        return [
            ("摄像头索引(0-15)", "cam_index", 0, 15, 1, "int"),
            ("执行:扫描摄像头", "scan_cameras", 0, 0, 0, "action"),
            ("执行:切换下一个摄像头", "next_cam", 0, 0, 0, "action"),
            ("执行:恢复默认参数", "reset_default", 0, 0, 0, "action"),

            ("显示状态栏", "show_status_bar", 0, 1, 1, "bool"),
            ("显示参数信息", "show_param_osd", 0, 1, 1, "bool"),
            ("显示录像规格", "show_rec_osd", 0, 1, 1, "bool"),
            ("显示时间水印", "show_timestamp", 0, 1, 1, "bool"),
            ("显示直方图", "show_hist", 0, 1, 1, "bool"),
            ("显示峰值对焦", "show_peak", 0, 1, 1, "bool"),
            ("显示斑马纹", "show_zebra", 0, 1, 1, "bool"),
            ("显示三分网格", "show_grid", 0, 1, 1, "bool"),
            ("显示假色", "show_false_color", 0, 1, 1, "bool"),
            ("显示中心十字", "show_center_cross", 0, 1, 1, "bool"),
            ("显示安全框", "show_safe_area", 0, 1, 1, "bool"),
            ("显示水平参考线", "show_level_line", 0, 1, 1, "bool"),

            ("采集宽度", "width", 320, 3840, 160, "int"),
            ("采集高度", "height", 240, 2160, 120, "int"),
            ("采集帧率", "fps", 5, 120, 5, "int"),
            ("录像宽度", "rec_width", 320, 3840, 160, "int"),
            ("录像高度", "rec_height", 240, 2160, 120, "int"),
            ("录像帧率", "rec_fps", 5, 120, 5, "int"),
            ("录像码率(kbps)", "rec_bitrate_kbps", 2000, 100000, 1000, "int"),
            ("关键帧间隔", "rec_gop", 1, 240, 1, "int"),
            ("照片质量", "jpeg_quality", 50, 100, 1, "int"),
            ("自拍定时(秒)", "self_timer", 0, 10, 1, "int"),

            ("自动曝光", "exposure_auto", 0, 1, 1, "bool"),
            ("曝光值", "exposure_absolute", 1, 2000, 1, "int"),
            ("曝光补偿", "exposure_compensation", -10, 10, 1, "int"),
            ("增益", "gain", 1.0, 16.0, 0.5, "float"),
            ("自动白平衡", "white_balance_auto", 0, 1, 1, "bool"),
            ("白平衡色温", "white_balance_temp", 2000, 10000, 100, "int"),
            ("亮度", "brightness", -64, 64, 1, "int"),
            ("对比度", "contrast", 0, 100, 1, "int"),
            ("饱和度", "saturation", 0, 100, 1, "int"),
            ("硬件锐化", "sharpness", 0, 255, 4, "int"),
            ("3D降噪(0去涂抹)", "denoise_3d", 0, 100, 5, "int"),
            ("HDR", "hdr", 0, 1, 1, "bool"),
            ("自动对焦", "focus_auto", 0, 1, 1, "bool"),
            ("手动对焦", "focus_absolute", 0, 1023, 8, "int"),

            ("软件锐化", "sw_sharp", -1.0, 2.0, 0.1, "float"),
            ("软件降噪", "sw_denoise", 0, 15, 1, "int"),
            ("软件对比度", "sw_contrast", 0.5, 2.0, 0.1, "float"),
            ("软件饱和度", "sw_saturation", 0.0, 2.0, 0.1, "float"),
            ("软件亮度", "sw_brightness", -80, 80, 1, "int"),
            ("伽马", "gamma", 0.3, 3.0, 0.1, "float"),
            ("数字变焦", "digital_zoom", 1.0, 4.0, 0.1, "float"),
            ("旋转角度", "rotate", 0, 270, 90, "int"),
            ("水平翻转", "flip_h", 0, 1, 1, "bool"),
            ("垂直翻转", "flip_v", 0, 1, 1, "bool"),
            ("斑马线阈值", "zebra_threshold", 200, 255, 5, "int"),

            # ===== 最后一页：自定义硬件外设 =====
            ("编码器启用", "periph_encoder_enable", 0, 1, 1, "bool"),
            ("编码器功能", "periph_encoder_action", 0, len(ENCODER_ACTIONS) - 1, 1, "enum", ENCODER_ACTIONS),
            ("编码器步进", "periph_encoder_step", 0.01, 2.0, 0.05, "float"),
            ("编码器反向", "periph_encoder_invert", 0, 1, 1, "bool"),

            ("按钮1功能", "periph_btn1_action", 0, len(BUTTON_ACTIONS) - 1, 1, "enum", BUTTON_ACTIONS),
            ("按钮2功能", "periph_btn2_action", 0, len(BUTTON_ACTIONS) - 1, 1, "enum", BUTTON_ACTIONS),
            ("按钮3功能", "periph_btn3_action", 0, len(BUTTON_ACTIONS) - 1, 1, "enum", BUTTON_ACTIONS),
            ("按钮4功能", "periph_btn4_action", 0, len(BUTTON_ACTIONS) - 1, 1, "enum", BUTTON_ACTIONS),
            ("按钮1键码", "periph_btn1_code", 0, 300, 1, "int"),
            ("按钮2键码", "periph_btn2_code", 0, 300, 1, "int"),
            ("按钮3键码", "periph_btn3_code", 0, 300, 1, "int"),
            ("按钮4键码", "periph_btn4_code", 0, 300, 1, "int"),
        ]

    def _format_item_value(self, item):
        name, key, lo, hi, step, typ = item[:6]
        val = self.cfg.get(key, lo)
        if typ == "bool":
            return "开" if int(val) else "关"
        if typ == "enum":
            choices = item[6]
            for label, v in choices:
                if v == val:
                    return label
            return str(val)
        if typ == "action":
            return "点击执行"
        return str(val)

    def adjust_setting(self, index, delta):
        items = self.setting_items()
        if index < 0 or index >= len(items):
            return
        item = items[index]
        name, key, lo, hi, step, typ = item[:6]

        if typ == "action":
            if key == "scan_cameras":
                self.scan_cameras(quiet=False)
            elif key == "next_cam":
                idx = (int(self.cfg.get("cam_index", 0)) + 1) % 16
                self.cfg["cam_index"] = idx
                save_cfg(self.cfg)
                self.set_msg(f"尝试切换摄像头索引 {idx}")
                self.open_source()
            elif key == "reset_default":
                self.cfg.clear()
                self.cfg.update(DEFAULT_CFG)
                save_cfg(self.cfg)
                self.recorder.cfg = self.cfg
                self.set_msg("已恢复默认参数")
                self.open_source()
            return

        if self.recorder.recording and (
            key.startswith("rec_") or key in ("width", "height", "fps", "cam_index")
        ):
            self.set_msg("录像中不能修改分辨率、帧率或摄像头")
            return

        val = self.cfg.get(key, lo)

        if typ == "bool":
            new_val = 1 - int(val) if delta != 0 else int(val)
        elif typ == "enum":
            choices = item[6]
            vals = [v for _, v in choices]
            try:
                cur = vals.index(val)
            except ValueError:
                cur = 0
            new_val = vals[(cur + int(delta)) % len(vals)]
        elif typ == "float":
            new_val = float(val) + float(delta) * float(step)
            new_val = max(float(lo), min(float(hi), new_val))
            new_val = round(new_val, 2)
        else:
            new_val = int(val) + int(delta) * int(step)
            new_val = max(int(lo), min(int(hi), new_val))

        old_val = self.cfg.get(key)
        self.cfg[key] = new_val
        save_cfg(self.cfg)

        # 摄像头索引/分辨率/帧率需要重新打开
        if key in ("cam_index", "width", "height", "fps"):
            ok = self.open_source()
            if not ok:
                self.cfg[key] = old_val
                save_cfg(self.cfg)
                self.open_source()
                return

        if key in (
            "exposure_auto", "exposure_absolute", "exposure_compensation", "gain",
            "white_balance_auto", "white_balance_temp",
            "brightness", "contrast", "saturation", "sharpness",
            "power_line", "denoise_3d", "hdr", "focus_auto", "focus_absolute"
        ):
            apply_camera_controls(self.cap, self.cfg, self.set_msg)

        self.set_msg(f"{name} = {self._format_item_value(item)}")

    # ================= 硬件动作 =================
    def trigger_action(self, action, delta=0):
        if action == "photo":
            self.request_photo()
        elif action == "record":
            self.toggle_record()
        elif action == "mode":
            self.on_button("mode_switch")
        elif action == "playback":
            if self.recorder.recording:
                self.set_msg("录像中不能切回放")
                return
            self.mode = "playback"
            self.playback_index = 0
            self.load_playback_item()
        elif action == "zoom_inc":
            self.change_zoom(+1)
        elif action == "zoom_dec":
            self.change_zoom(-1)
        elif action == "peak":
            self.cfg["show_peak"] = 0 if int(self.cfg["show_peak"]) else 1
            save_cfg(self.cfg)
        elif action == "zebra":
            self.cfg["show_zebra"] = 0 if int(self.cfg["show_zebra"]) else 1
            save_cfg(self.cfg)
        elif action == "hist":
            self.cfg["show_hist"] = 0 if int(self.cfg["show_hist"]) else 1
            save_cfg(self.cfg)
        elif action == "grid":
            self.cfg["show_grid"] = 0 if int(self.cfg["show_grid"]) else 1
            save_cfg(self.cfg)
        elif action == "next_cam":
            self.cfg["cam_index"] = (int(self.cfg.get("cam_index", 0)) + 1) % 16
            save_cfg(self.cfg)
            self.open_source()

    def change_zoom(self, sign):
        step = float(self.cfg.get("periph_encoder_step", 0.1))
        z = float(self.cfg.get("digital_zoom", 1.0)) + sign * step
        z = max(1.0, min(4.0, round(z, 2)))
        if z != self.cfg["digital_zoom"]:
            self.cfg["digital_zoom"] = z
            save_cfg(self.cfg)
            self.set_msg(f"数字变焦 = {z:.2f}x")

    def trigger_encoder(self, raw_delta):
        if not int(self.cfg.get("periph_encoder_enable", 1)):
            return
        delta = 1 if raw_delta > 0 else -1
        if int(self.cfg.get("periph_encoder_invert", 0)):
            delta = -delta
        action = self.cfg.get("periph_encoder_action", "zoom")
        step = float(self.cfg.get("periph_encoder_step", 0.1))

        if action == "zoom":
            self.change_zoom(delta)
        elif action == "exposure":
            self.cfg["exposure_absolute"] = max(1, min(2000, int(self.cfg["exposure_absolute"]) + delta * 5))
            save_cfg(self.cfg)
            apply_camera_controls(self.cap, self.cfg, self.set_msg)
            self.set_msg(f"曝光值 = {self.cfg['exposure_absolute']}")
        elif action == "gain":
            g = max(1.0, min(16.0, round(float(self.cfg["gain"]) + delta * step, 2)))
            self.cfg["gain"] = g
            save_cfg(self.cfg)
            apply_camera_controls(self.cap, self.cfg, self.set_msg)
            self.set_msg(f"增益 = {g}")
        elif action == "focus":
            f = max(0, min(1023, int(self.cfg["focus_absolute"]) + delta * 10))
            self.cfg["focus_absolute"] = f
            self.cfg["focus_auto"] = 0
            save_cfg(self.cfg)
            apply_camera_controls(self.cap, self.cfg, self.set_msg)
            self.set_msg(f"手动对焦 = {f}")

    def trigger_button(self, index):
        key = f"periph_btn{index}_action"
        action = self.cfg.get(key, "none")
        if action != "none":
            self.set_msg(f"按钮{index}执行: {ACTION_LABEL.get(action, action)}")
            self.trigger_action(action)

    def start_evdev_listener(self):
        if IS_WIN or self.evdev_thread_started:
            return
        if not int(self.cfg.get("periph_encoder_enable", 1)):
            return
        dev = self.cfg.get("periph_encoder_device", "/dev/input/event0")
        if not os.path.exists(dev):
            return

        def worker():
            try:
                fmt = "qqHHi"
                size = struct.calcsize(fmt)
                with open(dev, "rb") as f:
                    while self.running:
                        data = f.read(size)
                        if len(data) < size:
                            break
                        _, _, ev_type, ev_code, ev_val = struct.unpack(fmt, data)
                        if ev_type == 2 and ev_code in (0, 6, 7, 8) and ev_val != 0:
                            self.trigger_encoder(ev_val)
                        elif ev_type == 1 and ev_val == 1:
                            for i in range(1, 5):
                                if int(self.cfg.get(f"periph_btn{i}_code", 0)) == ev_code:
                                    self.trigger_button(i)
            except Exception as e:
                print("evdev listener:", e)

        threading.Thread(target=worker, daemon=True).start()
        self.evdev_thread_started = True

    def request_photo(self):
        delay = int(self.cfg.get("self_timer", 0))
        if delay > 0:
            self.photo_deadline = time.time() + delay
            self.photo_countdown = delay
            self.set_msg(f"自拍定时 {delay} 秒")
        else:
            self.pending_photo = True

    # ================= 触摸/鼠标 =================
    def update_zoom_from_slider(self, x, y):
        if not self.zoom_slider_rect:
            return
        x1, y1, x2, y2 = self.zoom_slider_rect
        t = (x - x1) / max(1, (x2 - x1))
        t = max(0.0, min(1.0, t))
        z = 1.0 + t * 3.0
        z = round(z, 2)
        if z != self.cfg["digital_zoom"]:
            self.cfg["digital_zoom"] = z
            save_cfg(self.cfg)
            self.set_msg(f"数字变焦 = {z:.2f}x")

    def on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if self.zoom_slider_rect:
                x1, y1, x2, y2 = self.zoom_slider_rect
                if x1 - 8 <= x <= x2 + 8 and y1 - 12 <= y <= y2 + 12:
                    self.dragging_zoom = True
                    self.update_zoom_from_slider(x, y)
                    return

            for name, rect in self.ui_buttons:
                x1, y1, x2, y2 = rect
                if x1 <= x <= x2 and y1 <= y <= y2:
                    self.on_button(name)
                    return
            self.set_msg("")

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.dragging_zoom:
                self.update_zoom_from_slider(x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            self.dragging_zoom = False

        elif event == cv2.EVENT_MOUSEWHEEL:
            try:
                wheel = cv2.getMouseWheelDelta(flags)
            except Exception:
                wheel = 120 if flags > 0 else -120
            if wheel != 0:
                self.trigger_encoder(wheel)

    def on_button(self, name):
        if name == "mode_switch":
            if self.recorder.recording:
                self.set_msg("录制中，请先停止录像再切换模式")
                return
            order = ["photo", "video", "playback", "settings"]
            idx = order.index(self.mode) if self.mode in order else 0
            self.mode = order[(idx + 1) % len(order)]
            if self.mode == "playback":
                self.playback_index = 0
                self.load_playback_item()
            elif self.mode == "settings":
                self.settings_index = 0
                self.settings_page = 0
            return

        if name == "shutter_photo":
            self.request_photo()
            return

        if name == "shutter_record":
            self.toggle_record()
            return

        if name == "play_prev":
            self.playback_next(-1)
            return

        if name == "play_next":
            self.playback_next(1)
            return

        if name == "play_play":
            self.playback_play()
            return

        if name == "play_del":
            self.playback_delete()
            return

        if name.startswith("quick_"):
            mapping = {
                "quick_grid": "show_grid",
                "quick_hist": "show_hist",
                "quick_peak": "show_peak",
                "quick_zebra": "show_zebra",
            }
            if name in mapping:
                k = mapping[name]
                self.cfg[k] = 0 if int(self.cfg[k]) else 1
                save_cfg(self.cfg)
                self.set_msg(f"{k} = {'开' if self.cfg[k] else '关'}")
            return

        if name.startswith("set_dec_"):
            self.adjust_setting(int(name.split("_")[-1]), -1)
            return

        if name.startswith("set_inc_"):
            self.adjust_setting(int(name.split("_")[-1]), 1)
            return

        if name == "set_prev_page":
            self.settings_page = max(0, self.settings_page - 1)
            return

        if name == "set_next_page":
            total = len(self.setting_items())
            per_page = self.get_settings_per_page()
            max_page = max(0, (total - 1) // per_page)
            self.settings_page = min(max_page, self.settings_page + 1)
            return

    def get_settings_per_page(self):
        header_h = 42
        footer_h = 46
        avail = self.H - header_h - footer_h
        row_h = 44
        return max(1, avail // row_h)

    # ================= UI 绘制 =================
    def draw_right_panel(self, disp):
        W, H = self.W, self.H
        main_w = self.main_w
        panel_w = self.panel_w

        cv2.rectangle(disp, (main_w, 0), (W, H), (20, 20, 20), -1)
        cv2.line(disp, (main_w, 0), (main_w, H), (90, 90, 90), 1)

        mode_map = {"photo": "拍照", "video": "录像", "playback": "回放", "settings": "设置"}
        mode_text = f"模式：{mode_map.get(self.mode, self.mode)}"
        bx1, by1, bx2, by2 = main_w + 6, 8, W - 6, 50
        cv2.rectangle(disp, (bx1, by1), (bx2, by2), (45, 45, 70), -1)
        cv2.rectangle(disp, (bx1, by1), (bx2, by2), (120, 120, 160), 1)
        tw, th = CN.size(mode_text, 17)
        CN.draw(disp, mode_text, bx1 + (bx2 - bx1 - tw) // 2, by1 + (by2 - by1 - th) // 2, size=17, color_bgr=(0, 255, 255))
        self.ui_buttons.append(("mode_switch", (bx1, by1, bx2, by2)))

        cx = main_w + panel_w // 2

        if self.mode in ("photo", "video"):
            cy = int(H * 0.36)
            r_outer = min(panel_w // 2 - 14, 42)
            r_inner = r_outer - 8

            if self.mode == "photo":
                cv2.circle(disp, (cx, cy), r_outer, (230, 230, 230), 4, cv2.LINE_AA)
                cv2.circle(disp, (cx, cy), r_inner, (245, 245, 245), -1, cv2.LINE_AA)
                txt = "拍照"
                color = (220, 220, 220)
                btn_name = "shutter_photo"
            else:
                rec = self.recorder.recording
                ring_color = (0, 0, 255) if rec else (230, 230, 230)
                cv2.circle(disp, (cx, cy), r_outer, ring_color, 4, cv2.LINE_AA)
                if rec:
                    s = int(r_inner * 0.55)
                    cv2.rectangle(disp, (cx - s, cy - s), (cx + s, cy + s), (0, 0, 255), -1)
                    txt = "停止"
                    color = (255, 255, 255)
                else:
                    cv2.circle(disp, (cx, cy), r_inner, (0, 0, 220), -1, cv2.LINE_AA)
                    txt = "录像"
                    color = (255, 255, 255)
                btn_name = "shutter_record"

            tw, th = CN.size(txt, 18)
            CN.draw(disp, txt, cx - tw // 2, cy + r_outer + 8, size=18, color_bgr=color)
            self.ui_buttons.append((btn_name, (cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer)))

            # 快捷开关 2x2
            qw = (panel_w - 18) // 2
            qh = 32
            qx1 = main_w + 6
            qy = cy + r_outer + 40
            quick_items = [
                ("quick_grid", "网格", "show_grid"),
                ("quick_hist", "直方", "show_hist"),
                ("quick_peak", "峰值", "show_peak"),
                ("quick_zebra", "斑马", "show_zebra"),
            ]
            for idx, (bname, label, cfg_key) in enumerate(quick_items):
                row = idx // 2
                col = idx % 2
                x1 = qx1 + col * (qw + 6)
                y1 = qy + row * (qh + 6)
                x2 = x1 + qw
                y2 = y1 + qh
                active = bool(int(self.cfg.get(cfg_key, 0)))
                bg = (30, 90, 30) if active else (40, 40, 40)
                border = (0, 220, 0) if active else (110, 110, 110)
                cv2.rectangle(disp, (x1, y1), (x2, y2), bg, -1)
                cv2.rectangle(disp, (x1, y1), (x2, y2), border, 1)
                tw, th = CN.size(label, 15)
                col_txt = (0, 255, 0) if active else (220, 220, 220)
                CN.draw(disp, label, x1 + (qw - tw) // 2, y1 + (qh - th) // 2, size=15, color_bgr=col_txt)
                self.ui_buttons.append((bname, (x1, y1, x2, y2)))

            # 变焦滑块
            sy = qy + 2 * (qh + 6) + 10
            if sy + 36 < H - 60:
                sx1 = main_w + 8
                sx2 = W - 8
                sy1 = sy + 18
                sy2 = sy1 + 14
                cv2.rectangle(disp, (sx1, sy1), (sx2, sy2), (50, 50, 50), -1)
                cv2.rectangle(disp, (sx1, sy1), (sx2, sy2), (130, 130, 130), 1)
                z = max(1.0, min(4.0, float(self.cfg["digital_zoom"])))
                t = (z - 1.0) / 3.0
                kx = int(sx1 + t * (sx2 - sx1))
                cv2.circle(disp, (kx, (sy1 + sy2) // 2), 9, (0, 220, 255), -1, cv2.LINE_AA)
                CN.draw(disp, f"变焦 {z:.2f}x", sx1, sy, size=15, color_bgr=(0, 255, 255))
                self.zoom_slider_rect = (sx1, sy1, sx2, sy2)

            # 底部状态
            st_y = H - 54
            rec_txt = "● 录制中" if self.recorder.recording else "待机"
            rec_col = (0, 0, 255) if self.recorder.recording else (180, 180, 180)
            tw, th = CN.size(rec_txt, 16)
            CN.draw(disp, rec_txt, cx - tw // 2, st_y, size=16, color_bgr=rec_col)
            fps_txt = f"{self.loop_fps:.1f} FPS"
            tw, th = CN.size(fps_txt, 15)
            CN.draw(disp, fps_txt, cx - tw // 2, st_y + 24, size=15, color_bgr=(180, 220, 255))

        elif self.mode == "playback":
            tips = ["点模式按钮切回", "下方选择文件"]
            for i, tip in enumerate(tips):
                tw, th = CN.size(tip, 15)
                CN.draw(disp, tip, cx - tw // 2, int(H * 0.35) + i * 26, size=15, color_bgr=(0, 255, 255) if i == 0 else (200, 200, 200))

        elif self.mode == "settings":
            tips = ["点 - / + 调节", "开关项点切换", "自动保存", "最后页为外设"]
            for i, tip in enumerate(tips):
                tw, th = CN.size(tip, 15)
                CN.draw(disp, tip, cx - tw // 2, int(H * 0.32) + i * 26, size=15, color_bgr=(0, 255, 255) if i == 0 else (200, 200, 200))

    def draw_main_preview(self, disp, frame):
        H, W = self.H, self.W
        main_w = self.main_w
        cv2.rectangle(disp, (0, 0), (main_w, H), (0, 0, 0), -1)

        if frame is None:
            CN.draw(disp, "无画面", 20, 40, size=20, color_bgr=(200, 200, 200))
            return

        fh, fw = frame.shape[:2]
        scale = min(main_w / max(1, fw), H / max(1, fh))
        nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
        resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        ox = (main_w - nw) // 2
        oy = (H - nh) // 2
        disp[oy:oy + nh, ox:ox + nw] = resized

        cfg = self.cfg

        if cfg["show_grid"]:
            for i in (1, 2):
                x = ox + nw * i // 3
                y = oy + nh * i // 3
                cv2.line(disp, (x, oy), (x, oy + nh), (100, 100, 100), 1)
                cv2.line(disp, (ox, y), (ox + nw, y), (100, 100, 100), 1)

        if int(cfg.get("show_safe_area", 0)):
            m = int(min(nw, nh) * 0.08)
            cv2.rectangle(disp, (ox + m, oy + m), (ox + nw - m, oy + nh - m), (0, 255, 255), 1)

        if int(cfg.get("show_center_cross", 0)):
            cx, cy = ox + nw // 2, oy + nh // 2
            cv2.line(disp, (cx - 14, cy), (cx + 14, cy), (0, 255, 255), 1)
            cv2.line(disp, (cx, cy - 14), (cx, cy + 14), (0, 255, 255), 1)

        if int(cfg.get("show_level_line", 0)):
            cy = oy + nh // 2
            cv2.line(disp, (ox + 20, cy), (ox + nw - 20, cy), (0, 255, 0), 1)

        if cfg["show_peak"]:
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            lap = cv2.Laplacian(gray, cv2.CV_64F)
            abs_lap = np.clip(np.abs(lap) * 4, 0, 255).astype(np.uint8)
            mask = abs_lap > 70
            roi = disp[oy:oy + nh, ox:ox + nw]
            roi[mask] = (0, 0, 255)

        if cfg["show_zebra"]:
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            mask = gray >= int(cfg["zebra_threshold"])
            ys, xs = np.where(mask)
            if len(xs) > 0:
                sel = ((xs + ys) % 8) == 0
                disp[oy + ys[sel], ox + xs[sel]] = (255, 0, 255)

        if cfg["show_hist"]:
            gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            hist = cv2.calcHist([gray], [0], None, [64], [0, 256]).flatten()
            hist = cv2.normalize(hist, None).flatten()
            bw, bh = 150, 48
            x0 = max(6, main_w - bw - 8)
            y0 = H - bh - 8
            cv2.rectangle(disp, (x0, y0), (x0 + bw, y0 + bh), (10, 10, 10), -1)
            cv2.rectangle(disp, (x0, y0), (x0 + bw, y0 + bh), (80, 80, 80), 1)
            for i in range(64):
                val = int(hist[i] * (bh - 6))
                x = x0 + int(i * bw / 64)
                cv2.line(disp, (x, y0 + bh - 3), (x, y0 + bh - 3 - val), (0, 255, 0), 1)

        if cfg["show_timestamp"]:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            CN.draw(disp, ts, ox + 10, oy + nh - 28, size=16, color_bgr=(255, 255, 255))

        bar_h = 0
        if cfg["show_status_bar"]:
            bar_h = 30
            overlay = disp.copy()
            cv2.rectangle(overlay, (0, 0), (main_w, bar_h), (0, 0, 0), -1)
            disp[:] = cv2.addWeighted(overlay, 0.55, disp, 0.45, 0)

            src_txt = f"{self.camera_name} {self.actual_w}x{self.actual_h}@{self.actual_fps:.0f}"
            rec_txt = "●录制中" if self.recorder.recording else ""
            info = f"{src_txt} {self.loop_fps:.1f}FPS {rec_txt} 电量:{self.battery}"
            CN.draw(disp, info, 8, 5, size=15, color_bgr=(0, 255, 255))

        lines = []
        if int(cfg.get("show_param_osd", 1)):
            exp_txt = "自动" if cfg["exposure_auto"] else str(cfg["exposure_absolute"])
            wb_txt = "自动" if cfg["white_balance_auto"] else f"{cfg['white_balance_temp']}K"
            lines.append(f"曝光:{exp_txt} 补偿:{cfg['exposure_compensation']} 增益:{cfg['gain']} 白平衡:{wb_txt} 3DNR:{cfg['denoise_3d']} 锐化:{cfg['sharpness']} HDR:{'开' if cfg['hdr'] else '关'}")
            lines.append(f"软锐化:{cfg['sw_sharp']} 软降噪:{cfg['sw_denoise']} 对比:{cfg['sw_contrast']} 饱和:{cfg['sw_saturation']} 伽马:{cfg['gamma']} 变焦:{cfg['digital_zoom']:.2f}x")
            lines.append(f"旋转:{cfg['rotate']} 翻转:H{cfg['flip_h']}/V{cfg['flip_v']} 自拍:{cfg['self_timer']}秒 斑马阈值:{cfg['zebra_threshold']}")
            if self.supported_note:
                lines.append("提示:" + self.supported_note)

        if int(cfg.get("show_rec_osd", 1)):
            enc_name = choose_encoder(cfg) or "无"
            lines.append(f"采集:{cfg['width']}x{cfg['height']}@{cfg['fps']} 录像:{cfg['rec_width']}x{cfg['rec_height']}@{cfg['rec_fps']} 码率:{cfg['rec_bitrate_kbps']}kbps GOP:{cfg['rec_gop']} 编码:{enc_name}")

        if lines:
            line_h = 19
            osd_y = bar_h + 4
            osd_h = len(lines) * line_h + 6
            roi_y1 = osd_y
            roi_y2 = min(H, osd_y + osd_h)
            roi = disp[roi_y1:roi_y2, 0:main_w]
            dark = roi.copy()
            dark[:] = (10, 10, 10)
            cv2.addWeighted(dark, 0.58, roi, 0.42, 0, roi)
            yy = osd_y + 2
            for ln in lines:
                CN.draw(disp, ln, 8, yy, size=13, color_bgr=(230, 230, 230))
                yy += line_h

        if self.photo_deadline > 0:
            remain = max(0, int(self.photo_deadline - time.time()))
            CN.draw(disp, f"自拍倒计时 {remain} 秒", ox + 20, oy + 40, size=22, color_bgr=(0, 0, 255))

    def draw_playback(self, disp):
        H, W = self.H, self.W
        main_w = self.main_w
        cv2.rectangle(disp, (0, 0), (main_w, H), (14, 14, 14), -1)
        CN.draw(disp, "回放", 10, 8, size=20, color_bgr=(0, 255, 255))
        CN.draw(disp, self.playback_caption, 10, 36, size=15, color_bgr=(210, 210, 210))
        top, bottom = 62, 46
        area_w = main_w - 16
        area_h = H - top - bottom - 8
        if self.playback_image is not None:
            img = self.playback_image
            fh, fw = img.shape[:2]
            scale = min(area_w / max(1, fw), area_h / max(1, fh))
            nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
            resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
            ox = (main_w - nw) // 2
            oy = top + (area_h - nh) // 2
            disp[oy:oy + nh, ox:ox + nw] = resized
        else:
            CN.draw(disp, "无预览图", 20, top + 20, size=18, color_bgr=(180, 180, 180))
        btn_y1, btn_y2 = H - 42, H - 6

        def add_btn(name, text, x1, x2, color=(220, 220, 220)):
            cv2.rectangle(disp, (x1, btn_y1), (x2, btn_y2), (40, 40, 40), -1)
            cv2.rectangle(disp, (x1, btn_y1), (x2, btn_y2), (110, 110, 110), 1)
            tw, th = CN.size(text, 16)
            CN.draw(disp, text, x1 + (x2 - x1 - tw) // 2, btn_y1 + (btn_y2 - btn_y1 - th) // 2, size=16, color_bgr=color)
            self.ui_buttons.append((name, (x1, btn_y1, x2, btn_y2)))

        margin = 6
        count = 4
        bw = (main_w - margin * (count + 1)) // count
        x = margin
        add_btn("play_prev", "上一张", x, x + bw); x += bw + margin
        add_btn("play_next", "下一张", x, x + bw); x += bw + margin
        add_btn("play_play", "播放", x, x + bw); x += bw + margin
        add_btn("play_del", "删除", x, x + bw, color=(255, 160, 160))

    def draw_settings(self, disp):
        H, W = self.H, self.W
        main_w = self.main_w
        cv2.rectangle(disp, (0, 0), (main_w, H), (14, 14, 14), -1)

        items = self.setting_items()
        per_page = self.get_settings_per_page()
        total_pages = max(1, (len(items) + per_page - 1) // per_page)
        self.settings_page = max(0, min(self.settings_page, total_pages - 1))
        start = self.settings_page * per_page
        end = min(len(items), start + per_page)

        header_h = 42
        footer_h = 46
        avail_h = H - header_h - footer_h
        row_h = max(1, avail_h // per_page)

        CN.draw(disp, f"参数设置 {self.settings_page + 1}/{total_pages} 页 自动保存", 10, 8, size=17, color_bgr=(0, 255, 255))
        cv2.line(disp, (0, header_h - 4), (main_w, header_h - 4), (80, 80, 80), 1)

        y = header_h
        for j in range(start, end):
            item = items[j]
            name, key, lo, hi, step, typ = item[:6]
            val_text = self._format_item_value(item)
            if j == self.settings_index:
                cv2.rectangle(disp, (0, y), (main_w, y + row_h - 2), (40, 40, 70), -1)

            CN.draw(disp, f"{j + 1}. {name}", 8, y + max(2, (row_h - 20) // 2), size=15, color_bgr=(230, 230, 230))

            btn_w = 44
            btn_h = row_h - 8
            y1 = y + 4
            y2 = y1 + btn_h
            x_inc2 = main_w - 8
            x_inc1 = x_inc2 - btn_w
            x_dec2 = x_inc1 - 8
            x_dec1 = x_dec2 - btn_w

            vw, vh = CN.size(val_text, 15)
            vx = x_dec1 - vw - 8
            CN.draw(disp, val_text, max(165, vx), y + (row_h - vh) // 2, size=15, color_bgr=(0, 255, 0))

            cv2.rectangle(disp, (x_dec1, y1), (x_dec2, y2), (55, 55, 55), -1)
            cv2.rectangle(disp, (x_dec1, y1), (x_dec2, y2), (130, 130, 130), 1)
            tw, th = CN.size("-", 18)
            CN.draw(disp, "-", x_dec1 + (btn_w - tw) // 2, y1 + (btn_h - th) // 2, size=18, color_bgr=(255, 255, 255))
            self.ui_buttons.append((f"set_dec_{j}", (x_dec1, y1, x_dec2, y2)))

            cv2.rectangle(disp, (x_inc1, y1), (x_inc2, y2), (55, 55, 55), -1)
            cv2.rectangle(disp, (x_inc1, y1), (x_inc2, y2), (130, 130, 130), 1)
            if typ == "bool":
                txt = "切换"
                sz = 14
            elif typ == "action":
                txt = "执行"
                sz = 14
            elif typ == "enum":
                txt = "切换"
                sz = 14
            else:
                txt = "+"
                sz = 18
            tw, th = CN.size(txt, sz)
            CN.draw(disp, txt, x_inc1 + (btn_w - tw) // 2, y1 + (btn_h - th) // 2, size=sz, color_bgr=(255, 255, 255))
            self.ui_buttons.append((f"set_inc_{j}", (x_inc1, y1, x_inc2, y2)))
            y += row_h

        btn_y1, btn_y2 = H - 40, H - 6
        bw = 110
        cv2.rectangle(disp, (8, btn_y1), (8 + bw, btn_y2), (45, 45, 45), -1)
        cv2.rectangle(disp, (8, btn_y1), (8 + bw, btn_y2), (120, 120, 120), 1)
        tw, th = CN.size("上一页", 16)
        CN.draw(disp, "上一页", 8 + (bw - tw) // 2, btn_y1 + (btn_y2 - btn_y1 - th) // 2, size=16, color_bgr=(220, 220, 220))
        self.ui_buttons.append(("set_prev_page", (8, btn_y1, 8 + bw, btn_y2)))

        x2 = main_w - 8
        x1 = x2 - bw
        cv2.rectangle(disp, (x1, btn_y1), (x2, btn_y2), (45, 45, 45), -1)
        cv2.rectangle(disp, (x1, btn_y1), (x2, btn_y2), (120, 120, 120), 1)
        tw, th = CN.size("下一页", 16)
        CN.draw(disp, "下一页", x1 + (bw - tw) // 2, btn_y1 + (btn_y2 - btn_y1 - th) // 2, size=16, color_bgr=(220, 220, 220))
        self.ui_buttons.append(("set_next_page", (x1, btn_y1, x2, btn_y2)))

    def draw_toast(self, disp):
        if not self.last_msg or (time.time() - self.last_msg_time > 4):
            return
        msg = self.last_msg
        tw, th = CN.size(msg, 16)
        box_w = min(self.main_w - 16, tw + 16)
        box_h = th + 10
        bx = max(4, (self.main_w - box_w) // 2)
        by = self.H - 44 - box_h - 4
        if self.mode == "settings":
            by = self.H - 92
        cv2.rectangle(disp, (bx, by), (bx + box_w, by + box_h), (0, 0, 0), -1)
        cv2.rectangle(disp, (bx, by), (bx + box_w, by + box_h), (0, 150, 0), 1)
        CN.draw(disp, msg, bx + 8, by + 4, size=16, color_bgr=(0, 255, 0))

    # ================= 主循环 =================
    def run(self):
        self.scan_cameras(quiet=True)
        if not self.open_source():
            print("没有可用输入源")
            return

        self.start_evdev_listener()

        win = "CyberCAM 触屏相机"
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win, self.on_mouse)

        self.fps_count = 0
        self.fps_t0 = time.time()

        while self.running:
            if self.source_kind == "camera" and (self.cap is None or not self.cap.isOpened()):
                self.open_source()

            ret, raw = self.read_source_frame()
            post = None
            if ret and raw is not None:
                # 摄像头实际尺寸可能和设定不同，不强行拉大，只记录实际值
                if self.source_kind == "camera":
                    self.actual_w = raw.shape[1]
                    self.actual_h = raw.shape[0]
                post = apply_post(raw, self.cfg)
                if self.recorder.recording:
                    self.recorder.write(post)

            # 自拍倒计时
            if self.photo_deadline > 0 and time.time() >= self.photo_deadline:
                self.photo_deadline = 0
                self.pending_photo = True

            if self.pending_photo and post is not None:
                self.pending_photo = False
                self.take_photo(post)

            self.fps_count += 1
            now = time.time()
            if now - self.fps_t0 >= 1.0:
                self.loop_fps = self.fps_count / (now - self.fps_t0)
                self.fps_count = 0
                self.fps_t0 = now

            if time.time() - self.bat_t > 1.0:
                self.battery = read_battery()
                self.bat_t = time.time()

            disp = np.zeros((self.H, self.W, 3), dtype=np.uint8)
            self.ui_buttons = []
            self.zoom_slider_rect = None

            if self.mode in ("photo", "video"):
                self.draw_main_preview(disp, post)
            elif self.mode == "playback":
                self.draw_playback(disp)
            elif self.mode == "settings":
                self.draw_settings(disp)

            self.draw_right_panel(disp)
            self.draw_toast(disp)

            cv2.imshow(win, disp)
            key = cv2.waitKey(1)

            if key != -1:
                k = key & 0xFF
                if k in (ord('q'), 27):
                    self.running = False
                elif k == ord(' '):
                    if self.mode == "photo":
                        self.request_photo()
                    elif self.mode == "video":
                        self.toggle_record()
                elif k == ord('1'):
                    self.trigger_button(1)
                elif k == ord('2'):
                    self.trigger_button(2)
                elif k == ord('3'):
                    self.trigger_button(3)
                elif k == ord('4'):
                    self.trigger_button(4)
                elif k == ord('+') or k == ord('='):
                    self.trigger_encoder(+1)
                elif k == ord('-'):
                    self.trigger_encoder(-1)

            if self.source_kind == "synthetic":
                target_dt = 1.0 / max(1, min(30, int(self.cfg["fps"])))
                used = time.time() - now
                if used < target_dt:
                    time.sleep(target_dt - used)

        if self.recorder.recording:
            self.recorder.stop()
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    app = CyberCamTouchApp()
    app.run()