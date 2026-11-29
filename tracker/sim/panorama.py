"""360-відео (equirectangular) як джерело кадрів віртуальної камери.

Відео 360° знято з однієї точки на всі боки, а камера установки лише обертається
навколо центру обертання (оптичний центр у симуляції там самий). Тому кадр
трекера для будь-яких кутів pan/tilt -- це перспективна проєкція панорами,
без паралаксу і без 3D-моделі сцени.

Формат: equirectangular, кадр 2:1. Стовпець -- довгота lon від −180° (лівий край)
до +180° (правий), центр кадру -- «перед» відео (lon = 0); рядок -- широта lat
від +90° (верх, зеніт) до −90° (низ, надир). Додатна lon -- праворуч, якщо
дивитися з центру сфери. Відео в EAC (кубічна проєкція YouTube) спершу
перетворити: ffmpeg -i in.mp4 -vf v360=eac:equirect out.mp4.

Прив'язка до світу симуляції (settings.py: yaw 0 = +y, додатний -- ліворуч;
pitch 0 = горизонт): «перед» відео дивиться на світовий yaw = yaw_deg,
pitch_deg піднімає його (вирівнювання горизонту), roll_deg -- поворот навколо
осі «вперед» відео. За нулів «перед» відео = напрям SIM_HOME (pan 90°, tilt 180°).

Класи:
    EquirectProjector -- кадр трекера (W×H, HFOV) з панорами для (yaw, pitch):
                         cv2.remap за картою, яка рахується лише при зміні кутів;
    EquirectVideo     -- програвач: фоновий потік декодування, кадр на момент t;
    VideoTruth        -- розмітка цілі у відео (CSV: час, lon/lat або пікселі
                         панорами) -> напрям у світі на момент кадру відео.
"""

import csv
import math
import threading
import time
from bisect import bisect_right
from collections import deque

import cv2
import numpy as np

from .render import basis


def video_basis(yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
    """Орти відео у світових осях: (R -- праворуч, F -- «перед», U -- вгору), рядками 3×3."""
    r, u, f = basis(yaw_deg, pitch_deg)
    if roll_deg:
        c, s = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
        r, u = c * r + s * u, -s * r + c * u
    return np.stack([r, f, u])


def lonlat_to_vector(lon_deg, lat_deg, vbasis):
    """Довгота/широта у відео -> одиничний напрям у світі (vbasis -- video_basis)."""
    lon, lat = math.radians(lon_deg), math.radians(lat_deg)
    v = np.array([math.cos(lat) * math.sin(lon), math.cos(lat) * math.cos(lon), math.sin(lat)])
    return v @ vbasis  # компоненти (праворуч, вперед, вгору) у базисі відео -> світ


def vector_to_lonlat(v, vbasis):
    """Напрям у світі -> (lon, lat) у відео, градуси."""
    vr, vf, vu = vbasis @ np.asarray(v, float)
    return math.degrees(math.atan2(vr, vf)), math.degrees(math.atan2(vu, math.hypot(vr, vf)))


def lonlat_to_pixel(lon_deg, lat_deg, width, height):
    """Довгота/широта -> пікселі панорами (неперервні, піксель i займає [i, i+1))."""
    return (lon_deg / 360.0 + 0.5) * width, (0.5 - lat_deg / 180.0) * height


def pixel_to_lonlat(u, v, width, height):
    """Пікселі панорами (неперервні) -> довгота/широта, градуси."""
    return (u / width - 0.5) * 360.0, (0.5 - v / height) * 180.0


class EquirectProjector:
    """Перспективний кадр (як PinholeCamera з тим самим HFOV) із панорами."""

    def __init__(self, width, height, hfov_deg, yaw_deg=0.0, pitch_deg=0.0, roll_deg=0.0):
        self.width, self.height = int(width), int(height)
        f = (self.width / 2) / math.tan(math.radians(hfov_deg) / 2)
        cx, cy = self.width / 2, self.height / 2
        # Промінь через центр пікселя: d + r·a + u·b (як PinholeCamera.pixel_ray).
        xs = (np.arange(self.width, dtype=np.float32) + 0.5 - cx) / f
        ys = -(np.arange(self.height, dtype=np.float32) + 0.5 - cy) / f
        self._a, self._b = np.meshgrid(xs, ys)
        self.vbasis = video_basis(yaw_deg, pitch_deg, roll_deg)
        self._key = None
        self._maps = None

    def maps(self, yaw, pitch, pano_w, pano_h):
        """Карти cv2.remap (float32) для орієнтації камери; кешуються, поки кути ті самі."""
        key = (round(float(yaw), 4), round(float(pitch), 4), pano_w, pano_h)
        if key == self._key:
            return self._maps
        r, u, d = basis(yaw, pitch)
        # Камера -> світ -> базис відео одним множенням 3×3: v_video = K @ (a, b, 1).
        k = (self.vbasis @ np.stack([r, u, d], axis=1)).astype(np.float32)
        a, b = self._a, self._b
        vr = k[0, 0] * a + k[0, 1] * b + k[0, 2]
        vf = k[1, 0] * a + k[1, 1] * b + k[1, 2]
        vu = k[2, 0] * a + k[2, 1] * b + k[2, 2]
        # cv2.phase/magnitude -- у кілька разів швидші за np.arctan2 (карта рахується
        # на кожному кадрі, поки камера рухається). phase дає кут у [0, 2π).
        lon = cv2.phase(vf, vr)  # atan2(vr, vf) mod 2π; зсув на 2π знімає BORDER_WRAP
        lat = cv2.phase(cv2.magnitude(vr, vf), vu)  # [0, π/2] вгору, (3π/2, 2π) вниз
        lat[lat > math.pi] -= np.float32(2 * math.pi)
        # Неперервні пікселі -> координати OpenCV (центр пікселя 0 -- у 0.5).
        mx = lon * np.float32(0.5 / math.pi * pano_w) + np.float32(0.5 * pano_w - 0.5)
        mx[mx >= pano_w] -= np.float32(pano_w)
        my = lat * np.float32(-pano_h / math.pi) + np.float32(0.5 * pano_h - 0.5)
        np.clip(my, 0, pano_h - 1, out=my)
        self._key, self._maps = key, (mx, my)
        return self._maps

    def render(self, pano, yaw, pitch):
        """Кадр BGR (H, W, 3) з панорами pano для (yaw, pitch) камери у світових кутах."""
        mx, my = self.maps(yaw, pitch, pano.shape[1], pano.shape[0])
        # По горизонталі панорама замкнена (−180° = +180°) -- BORDER_WRAP.
        return cv2.remap(pano, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)


class EquirectVideo:
    """Програвач 360-відео для симуляції.

    frame_at(t) -> (video_t, панорама): кадр, що відповідає моменту t від старту
    (t = 0 -- перший кадр, з урахуванням start_s). Декодування -- у фоновому
    потоці на кілька кадрів уперед. Якщо декодер не встигає за реальним часом,
    зайві кадри пропускаються (grab без перетворення кольору), а frame_at віддає
    найновіший готовий кадр -- як жива камера. video_t -- справжній час
    показаного кадру у відео (с від його початку), за ним береться розмітка.

    loop=True -- після кінця відео починається спочатку (з 0, а не з start_s).
    max_width -- зменшити панораму до цієї ширини (8K відео -- менше пам'яті й
    часу на кадр; для кадру 640 px з HFOV 60° вистачає ~3840).
    """

    LOOKAHEAD = 3  # скільки кадрів декодувати наперед
    START_TIMEOUT_S = 10.0  # скільки чекати перший кадр

    def __init__(self, path, start_s=0.0, loop=True, max_width=None):
        self.path = str(path)
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Не вдалося відкрити 360-відео: {self.path}")
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or 30.0
        if not 1.0 <= self.fps <= 240.0:
            self.fps = 30.0
        self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.src_size = (int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.duration_s = self.frame_count / self.fps if self.frame_count > 0 else None
        self.loop = bool(loop)
        self.max_width = int(max_width) if max_width else None
        self._start_idx = max(0, int(round(float(start_s) * self.fps)))
        if self.frame_count and self._start_idx >= self.frame_count:
            raise ValueError(f"start {start_s} с за межами відео ({self.duration_s:.1f} с)")
        if self._start_idx:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, self._start_idx)
        w, h = self.src_size
        if w and h and abs(w / h - 2.0) > 0.05:
            print(f"[360] Увага: кадр відео {w}×{h}, а equirectangular має пропорцію 2:1 -- "
                  "можливо, інша проєкція (EAC, cubemap, fisheye). Див. docs/VIDEO360.md.")

        self.size = None  # розмір панорами після max_width
        self.ended = False  # loop=False і відео скінчилося -- показується останній кадр
        self.skipped = 0  # скільки кадрів пропущено, бо декодер не встигав
        self.decode_s = 0.0  # тривалість декодування останнього кадру
        self._frames = deque()  # (n -- номер від старту, video_t, панорама)
        self._n_next = 0  # номер наступного кадру від старту (неперервний і через цикли)
        self._idx = self._start_idx  # номер наступного кадру у файлі
        self._wanted_n = 0
        self._last = None
        self._cond = threading.Condition()
        self._stop = False
        self._error = None
        self._thread = threading.Thread(target=self._loop, name="video360", daemon=True)
        self._thread.start()

    # ---- для SimCamera ----
    def frame_at(self, t):
        """(video_t, панорама BGR) для моменту t від старту, с."""
        n = max(0, int(math.floor(t * self.fps + 1e-6)))
        deadline = time.monotonic() + (self.START_TIMEOUT_S if self._last is None else 0.5 / self.fps)
        with self._cond:
            self._wanted_n = max(self._wanted_n, n)
            self._cond.notify_all()
            while True:
                while self._frames and self._frames[0][0] <= n:
                    self._last = self._frames.popleft()
                if self._error is not None and self._last is None:
                    raise RuntimeError(f"360-відео: {self._error}")
                fresh = self._last is not None and self._last[0] >= n
                left = deadline - time.monotonic()
                if fresh or self.ended or self._error is not None or left <= 0:
                    break
                self._cond.wait(left)
            if self._last is None:
                raise RuntimeError(f"360-відео не віддало жодного кадру: {self.path}")
            return self._last[1], self._last[2]

    def close(self):
        with self._cond:
            self._stop = True
            self._cond.notify_all()
        self._thread.join(timeout=2.0)
        self._cap.release()

    # ---- потік декодування ----
    def _loop(self):
        try:
            while True:
                with self._cond:
                    while not self._stop and self._n_next > self._wanted_n + self.LOOKAHEAD:
                        self._cond.wait(0.1)
                    if self._stop:
                        return
                    behind = self._n_next < self._wanted_n  # цей кадр уже запізно показувати
                if behind:
                    ok = self._cap.grab()
                    if ok:
                        self.skipped += 1
                        self._advance()
                        continue
                else:
                    start = time.perf_counter()
                    ok, img = self._cap.read()
                    if ok:
                        img = self._prepare(img)
                        self.decode_s = time.perf_counter() - start
                        item = (self._n_next, self._idx / self.fps, img)
                        self._advance()
                        with self._cond:
                            self._frames.append(item)
                            self._cond.notify_all()
                        continue
                # Кінець файлу (або помилка читання).
                if self.loop and self._idx > 0:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self._idx = 0
                    continue
                with self._cond:
                    self.ended = True
                    self._cond.notify_all()
                return
        except Exception as exc:  # не вбиваємо симуляцію мовчки -- помилку побачить frame_at
            with self._cond:
                self._error = f"{type(exc).__name__}: {exc}"
                self._cond.notify_all()

    def _advance(self):
        self._n_next += 1
        self._idx += 1

    def _prepare(self, img):
        if self.max_width and img.shape[1] > self.max_width:
            h = int(round(img.shape[0] * self.max_width / img.shape[1]))
            img = cv2.resize(img, (self.max_width, h), interpolation=cv2.INTER_AREA)
        self.size = (img.shape[1], img.shape[0])
        return img


class VideoTruth:
    """Розмітка цілі в 360-відео: напрям на ціль для моменту відео.

    CSV з заголовком, роздільник -- кома. Час: стовпець t (с від початку відео)
    або frame (номер кадру, з 0; потрібен fps). Положення центру цілі: lon_deg,
    lat_deg (див. формат на початку модуля) або u_px, v_px -- пікселі панорами
    оригінальної роздільності (потрібен розмір pano_size). Необов'язковий
    стовпець visible (1/0). Рядки без положення -- ціль не видно.

    at(video_t) -> (lon, lat) або None: між сусідніми видимими відліками --
    інтерполяція по дузі великого кола, якщо проміжок ≤ max_gap_s; інакше --
    найближчий відлік не далі за півкадру (або за max_gap_s, якщо fps невідомий).
    """

    def __init__(self, path, fps=None, pano_size=None, max_gap_s=0.5):
        self.path = str(path)
        self.max_gap_s = float(max_gap_s)
        self._tol = 0.5 / fps if fps else self.max_gap_s
        rows = []
        with open(self.path, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                row = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
                t = self._time(row, fps)
                if t is None:
                    continue
                pos = self._lonlat(row, pano_size)
                vis = row.get("visible", "1") not in ("0", "false", "False", "")
                rows.append((t, pos if vis else None))
        if not rows:
            raise ValueError(f"Розмітка 360-відео порожня або без стовпців t/frame: {self.path}")
        rows.sort(key=lambda r: r[0])
        self._t = [r[0] for r in rows]
        self._pos = [r[1] for r in rows]
        self._vec = [None if p is None else lonlat_to_vector(p[0], p[1], np.eye(3)) for p in self._pos]

    @staticmethod
    def _time(row, fps):
        if row.get("t"):
            return float(row["t"])
        if row.get("frame") and fps:
            return int(float(row["frame"])) / fps
        if row.get("frame"):
            raise ValueError("Розмітка за номером кадру (frame) потребує fps відео.")
        return None

    @staticmethod
    def _lonlat(row, pano_size):
        if row.get("lon_deg") and row.get("lat_deg"):
            return float(row["lon_deg"]), float(row["lat_deg"])
        if row.get("u_px") and row.get("v_px"):
            if not pano_size:
                raise ValueError("Розмітка в пікселях (u_px, v_px) потребує розміру панорами.")
            return pixel_to_lonlat(float(row["u_px"]), float(row["v_px"]), *pano_size)
        return None

    @property
    def span(self):
        return self._t[0], self._t[-1]

    def at(self, video_t):
        i = bisect_right(self._t, video_t)  # _t[i-1] ≤ video_t < _t[i]
        a, b = i - 1, i
        va = self._vec[a] if a >= 0 else None
        vb = self._vec[b] if b < len(self._t) else None
        if va is not None and vb is not None and self._t[b] - self._t[a] <= self.max_gap_s:
            k = (video_t - self._t[a]) / max(self._t[b] - self._t[a], 1e-9)
            v = _slerp(va, vb, k)
            return vector_to_lonlat(v, np.eye(3))
        best = None
        for j in (a, b):
            if 0 <= j < len(self._t) and self._pos[j] is not None:
                dt = abs(self._t[j] - video_t)
                if dt <= self._tol and (best is None or dt < best[0]):
                    best = (dt, self._pos[j])
        return None if best is None else best[1]


def _slerp(a, b, k):
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    ang = math.acos(dot)
    if ang < 1e-6:
        return a
    s = math.sin(ang)
    return (math.sin((1 - k) * ang) * a + math.sin(k * ang) * b) / s
