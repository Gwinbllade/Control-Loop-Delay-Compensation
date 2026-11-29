"""Синтетичне 360-відео (equirectangular) з відомою правдою -- для перевірки режиму 360-відео.

Панорама: небо-градієнт, земля з шаховою сіткою (камера на 1.2 м), мітки довготи
кожні 30° на горизонті (0 -- «перед» відео). Ціль -- червона куля, що рухається
по довготі/широті (вище горизонту: камера установки нижче нього не дивиться) і
на 1 с зникає. Поруч пишеться розмітка цілі у форматі panorama.VideoTruth.

Викликається з GUI (каталог 360-відео) і з tools/make_test360.py.
"""

import csv
import math
import os

import cv2
import numpy as np

from .panorama import lonlat_to_pixel

CAM_HEIGHT_M = 1.2
BALL_RADIUS_DEG = 2.2  # ≈ 0.6 м на 8 м -- як дрон у симуляції за замовчуванням
HIDDEN = (12.0, 13.0)  # інтервал, коли ціль не намальовано, с


class Cancelled(Exception):
    """Створення або завантаження відео скасовано (cancel.is_set()); також video_sources.Cancelled."""


def target_lonlat(t):
    """Траєкторія цілі: «вісімка» ±70° по довготі, 6–26° по широті."""
    lon = 70.0 * math.sin(2 * math.pi * t / 10.0)
    lat = 16.0 + 10.0 * math.sin(2 * math.pi * t / 6.0)
    return lon, lat


def background(w, h):
    """Статична панорама BGR."""
    u = (np.arange(w) + 0.5) / w
    v = (np.arange(h) + 0.5) / h
    lon = (u - 0.5) * 2 * np.pi
    lat = (0.5 - v) * np.pi
    lon, lat = np.meshgrid(lon, lat)
    img = np.zeros((h, w, 3), np.float32)
    sky = lat >= 0
    k = np.clip(lat / np.radians(60), 0, 1)[..., None]
    img[:] = np.array([246, 236, 218], np.float32) * (1 - k) + np.array([215, 160, 95], np.float32) * k
    # Земля: перетин променя з площиною на CAM_HEIGHT_M нижче камери.
    down = ~sky
    dist = CAM_HEIGHT_M / np.maximum(np.tan(-lat[down]), 1e-3)
    gx = dist * np.sin(lon[down])
    gy = dist * np.cos(lon[down])
    checker = ((np.floor(gx / 2.0) + np.floor(gy / 2.0)) % 2).astype(np.float32)
    ground = np.where(checker[:, None] > 0, [[95, 140, 120]], [[70, 110, 95]]).astype(np.float32)
    fog = np.clip(dist / 80.0, 0, 1)[:, None]
    img[down] = ground * (1 - fog) + np.array([150, 186, 172], np.float32) * fog
    img = img.astype(np.uint8)
    # Мітки довготи на горизонті: лінії й підписи.
    horizon = int(h / 2)
    band = int(h * 0.04)
    for deg in range(-180, 180, 30):
        x = int(round(lonlat_to_pixel(deg, 0, w, h)[0]))
        cv2.line(img, (x, horizon - band), (x, horizon + band // 2), (40, 40, 40), max(1, w // 1500))
        cv2.putText(img, f"{deg:+d}" if deg else "0", (x + w // 400, horizon - band // 3),
                    cv2.FONT_HERSHEY_SIMPLEX, w / 2400, (40, 40, 40), max(1, w // 1200), cv2.LINE_AA)
    cv2.line(img, (0, horizon), (w, horizon), (60, 60, 60), max(1, w // 2000))
    return img


def draw_ball(img, lon_deg, lat_deg, radius_deg):
    """Червона куля з простим затіненням -- лише в межах її рамки на панорамі."""
    h, w = img.shape[:2]
    lat_lo, lat_hi = lat_deg - radius_deg * 1.2, lat_deg + radius_deg * 1.2
    span = radius_deg * 1.2 / max(math.cos(math.radians(lat_deg)), 0.05)
    x0, y0 = lonlat_to_pixel(lon_deg - span, lat_hi, w, h)
    x1, y1 = lonlat_to_pixel(lon_deg + span, lat_lo, w, h)
    x0, x1 = int(math.floor(x0)), int(math.ceil(x1))
    y0, y1 = max(0, int(math.floor(y0))), min(h, int(math.ceil(y1)))
    xs = np.arange(x0, x1)
    lon = np.radians((xs + 0.5) / w * 360.0 - 180.0)
    lat = np.radians(90.0 - (np.arange(y0, y1) + 0.5) / h * 180.0)
    lon, lat = np.meshgrid(lon, lat)
    c_lon, c_lat = math.radians(lon_deg), math.radians(lat_deg)
    cos_d = np.sin(lat) * math.sin(c_lat) + np.cos(lat) * math.cos(c_lat) * np.cos(lon - c_lon)
    d = np.degrees(np.arccos(np.clip(cos_d, -1, 1)))
    inside = d < radius_deg
    shade = (0.6 + 0.4 * np.sqrt(np.clip(1 - (d / radius_deg) ** 2, 0, 1)))[inside]
    cols = xs % w  # обгортання по довготі
    patch = img[y0:y1][:, cols]
    patch[inside] = (np.array([30, 30, 210], np.float32) * shade[:, None]).astype(np.uint8)
    img[y0:y1, cols] = patch


def truth_path_for(video_path):
    """Шлях розмітки поруч із відео: <назва>_truth.csv."""
    return os.path.splitext(video_path)[0] + "_truth.csv"


def generate(out, size=(3840, 1920), duration=20.0, fps=30.0, target=True, progress=None, cancel=None):
    """Пише відео out (mp4v) і, якщо target, розмітку; повертає (шлях відео, шлях розмітки | None).

    progress(частка 0..1) -- для GUI; cancel -- threading.Event: якщо встановлено,
    незавершені файли видаляються і кидається Cancelled.
    """
    w, h = int(size[0]), int(size[1])
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    truth_path = truth_path_for(out) if target else None
    bg = background(w, h)
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Не вдалося створити {out}")
    n = int(round(duration * fps))
    fh = open(truth_path, "w", newline="", encoding="utf-8") if truth_path else None
    done = False
    try:
        rows = csv.writer(fh) if fh else None
        if rows:
            rows.writerow(["frame", "t", "lon_deg", "lat_deg", "visible"])
        for i in range(n):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            t = i / fps
            lon, lat = target_lonlat(t)
            visible = target and not (HIDDEN[0] <= t < HIDDEN[1])
            img = bg.copy()
            if visible:
                draw_ball(img, lon, lat, BALL_RADIUS_DEG)
            writer.write(img)
            if rows:
                rows.writerow([i, f"{t:.4f}", f"{lon:.4f}", f"{lat:.4f}", int(visible)])
            if progress is not None and (i % 10 == 0 or i == n - 1):
                progress((i + 1) / n)
        done = True
    finally:
        writer.release()
        if fh:
            fh.close()
        if not done:
            for path in (out, truth_path):
                if path and os.path.exists(path):
                    os.remove(path)
    return out, truth_path
