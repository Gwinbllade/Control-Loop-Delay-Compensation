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


LOOP_MODES = ("restart", "pingpong", "off")


def loop_mode(value):
    """Режим повтору з bool (старі config) або рядка: restart | pingpong | off."""
    if value is True or value is None:
        return "restart"
    if value is False:
        return "off"
    value = str(value).lower()
    if value not in LOOP_MODES:
        raise ValueError(f"Невідомий режим повтору 360-відео: {value} (є: {', '.join(LOOP_MODES)})")
    return value


def detect_letterbox(frame, thresh=16, aspect_tol=0.03):
    """Чорні смуги навколо панорами 2:1 (напр. 1920×960 у кадрі 1920×1080): (x0, y0, x1, y1) або None.

    Обрізається, лише якщо кадр сам не 2:1, а вміст без суцільно чорних рядків/стовпців
    (максимум яскравості < thresh) -- 2:1; інакше темне небо вночі прийняли б за смугу.
    """
    h, w = frame.shape[:2]
    if abs(w / h - 2.0) <= aspect_tol * 2.0:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rows = np.nonzero(gray.max(axis=1) >= thresh)[0]
    cols = np.nonzero(gray.max(axis=0) >= thresh)[0]
    if not len(rows) or not len(cols):
        return None
    x0, x1, y0, y1 = int(cols[0]), int(cols[-1]) + 1, int(rows[0]), int(rows[-1]) + 1
    cw, ch = x1 - x0, y1 - y0
    if (cw, ch) == (w, h) or abs(cw / ch - 2.0) > aspect_tol * 2.0:
        return None
    # Рівно 2:1 (кодування дає ±1–2 px нерівних країв): висота -- з ширини, по центру смуги.
    ch2 = min(h, cw // 2)
    yc = (y0 + y1) // 2
    y0 = max(0, min(h - ch2, yc - ch2 // 2))
    return x0, y0, x1, y0 + ch2


class EquirectVideo:
    """Програвач 360-відео для симуляції.

    frame_at(t) -> (video_t, панорама): кадр, що відповідає моменту t від старту
    (t = 0 -- перший кадр, з урахуванням start_s). Декодування -- у фоновому
    потоці на кілька кадрів уперед. Якщо декодер не встигає за реальним часом,
    зайві кадри пропускаються, а frame_at віддає найновіший готовий кадр -- як
    жива камера. video_t -- справжній час показаного кадру у відео (с від його
    початку), за ним береться розмітка (при відтворенні назад -- теж).

    loop -- що робити в кінці відео:
        "restart"  -- знову з кадру 0 (True у старих config.json);
        "pingpong" -- туди-назад: 0 → N−1, N−2 → 0, 1 → N−1, … (кожен другий повтор
                      у зворотному напрямку, кадр на розвороті не дублюється);
        "off"      -- лишається останній кадр (False).
    Кодеки декодуються лише вперед, а перемотування в 4K-відео коштує 0.15–2 с,
    тому для "pingpong" кадри кешуються в RAM (до cache_mb) і назад, а далі й
    уперед, відео грає з пам'яті. Що в кеш не влізло -- декодується назад блоками:
    перемотування на початок блоку і декодування його вперед (може не встигати за
    реальним часом -- тоді кадри пропускаються, video_t лишається правильним).

    Чорні смуги навколо панорами 2:1 (detect_letterbox) обрізаються автоматично;
    src_size -- розмір панорами після обрізання (у ньому u_px/v_px розмітки),
    file_size -- кадру у файлі.

    max_width -- зменшити панораму до цієї ширини (8K відео -- менше пам'яті й
    часу на кадр; для кадру 640 px з HFOV 60° вистачає ~3840).
    """

    LOOKAHEAD = 3  # скільки кадрів декодувати наперед
    START_TIMEOUT_S = 10.0  # скільки чекати перший кадр
    CHUNK_MB = 512  # блок декодування назад, коли кадра немає в кеші

    def __init__(self, path, start_s=0.0, loop="restart", max_width=None, cache_mb=2048):
        self.path = str(path)
        self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            raise RuntimeError(f"Не вдалося відкрити 360-відео: {self.path}")
        self.fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or 30.0
        if not 1.0 <= self.fps <= 240.0:
            self.fps = 30.0
        self.frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.file_size = (int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                          int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.duration_s = self.frame_count / self.fps if self.frame_count > 0 else None
        self.loop = loop_mode(loop)
        self.max_width = int(max_width) if max_width else None
        self.cache_mb = float(cache_mb)
        self._start_idx = max(0, int(round(float(start_s) * self.fps)))
        if self.frame_count and self._start_idx >= self.frame_count:
            raise ValueError(f"start {start_s} с за межами відео ({self.duration_s:.1f} с)")

        ok, first = self._cap.read()
        if not ok:
            raise RuntimeError(f"360-відео не віддало жодного кадру: {self.path}")
        self.crop = detect_letterbox(first)
        if self.crop is not None:
            x0, y0, x1, y1 = self.crop
            self.src_size = (x1 - x0, y1 - y0)
        else:
            self.src_size = self.file_size
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, self._start_idx)
        w, h = self.src_size
        if w and h and abs(w / h - 2.0) > 0.05:
            print(f"[360] Увага: кадр відео {w}×{h}, а equirectangular має пропорцію 2:1 -- "
                  "можливо, інша проєкція (EAC, cubemap, fisheye). Див. docs/VIDEO360.md.")

        self.size = None  # розмір панорами після обрізання і max_width
        self.ended = False  # loop="off" і відео скінчилося -- показується останній кадр
        self.skipped = 0  # скільки кадрів пропущено, бо декодер не встигав
        self.decode_s = 0.0  # тривалість декодування останнього кадру
        self.reverse_seeks = 0  # скільки разів назад довелося перемотувати (кадрів не було в кеші)
        self._frames = deque()  # (n -- номер від старту, video_t, панорама)
        self._n_next = 0  # номер наступного кадру від старту (неперервний і через повтори)
        self._idx = self._start_idx  # номер у файлі кадру, який іде наступним
        self._dir = 1  # напрям відтворення: 1 -- вперед, −1 -- назад
        self._pos = self._start_idx  # куди вказує декодер (наступний cap.read())
        self._n_file = None  # справжня кількість кадрів, відома після першого кінця
        self._cache = {} if self.loop == "pingpong" else None  # номер у файлі -> панорама
        self._cache_bytes = 0
        self._chunk = {}  # блок для декодування назад (поза кешем)
        self._decoded = False  # останній _frame декодував кадр (а не взяв з кешу)
        self._wanted_n = 0
        self._last = None
        self._cond = threading.Condition()
        self._stop = False
        self._error = None
        self._thread = threading.Thread(target=self._loop, name="video360", daemon=True)
        self._thread.start()

    @property
    def cached_frames(self):
        return 0 if self._cache is None else len(self._cache)

    def cache_need_mb(self):
        """Скільки пам'яті потрібно, щоб усе відео грало туди-назад з RAM (за frame_count), МБ."""
        n = max(self.frame_count, 1)
        return n * self._frame_mb()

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
        self._cache = None
        self._chunk = {}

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
                idx = self._idx
                if self._n_file is not None and not 0 <= idx < self._n_file:
                    if not self._turn():
                        return
                    continue
                if behind and self._dir < 0:
                    # Назад кадр без кешу -- це перемотування і декодування блоку (до 2 с у 4K):
                    # пропущені кадри не декодуємо, а одразу переходимо до потрібного.
                    with self._cond:
                        lag = self._wanted_n - self._n_next
                    lag = min(lag, idx + 1)  # не далі за кадр 0 -- там розворот
                    self._n_next += lag
                    self._idx -= lag
                    self.skipped += lag
                    continue
                start = time.perf_counter()
                self._decoded = False
                img = self._frame(idx, need=not behind)
                if img is None and self._dir > 0 and self._pos == idx:
                    # Кінець файлу на першому проході: тепер відома справжня довжина.
                    self._n_file = idx
                    if not self._turn():
                        return
                    continue
                n = self._n_next
                self._n_next += 1
                self._idx += self._dir
                # Пропускаємо лише те, що нічого не коштувало (кеш, grab); кадр, який довелося
                # декодувати (перший прохід «туди-назад» заповнює кеш), показуємо навіть із
                # запізненням -- інакше картинка застигає, поки декодер не наздожене.
                if img is None or img is False or (behind and not self._decoded):
                    self.skipped += 1
                    continue
                self.decode_s = time.perf_counter() - start
                with self._cond:
                    self._frames.append((n, idx / self.fps, img))
                    self._cond.notify_all()
        except Exception as exc:  # не вбиваємо симуляцію мовчки -- помилку побачить frame_at
            with self._cond:
                self._error = f"{type(exc).__name__}: {exc}"
                self._cond.notify_all()

    def _turn(self):
        """Кінець проходу (idx вийшов за межі файлу): повтор за режимом; False -- відео скінчилося."""
        last = self._n_file - 1
        if self.loop == "off" or last < 0 or (self.loop == "restart" and last == 0):
            with self._cond:
                self.ended = True
                self._cond.notify_all()
            return False
        if self.loop == "restart":
            self._dir, self._idx = 1, 0
        elif self._dir > 0:  # pingpong: розворот назад, без повтору останнього кадру
            self._dir, self._idx = -1, max(0, last - 1)
        else:  # pingpong: розворот уперед, без повтору кадру 0
            self._dir, self._idx = 1, min(1, last)
        return True

    def _frame(self, idx, need=True):
        """Панорама кадру idx файлу (з кешу або декодована); None -- кінець файлу.

        need=False -- кадр пропускається (декодер відстає): уперед -- grab без
        перетворення, якщо кадр не треба класти в кеш.
        """
        if self._cache is not None and idx in self._cache:
            return self._cache[idx]
        if idx in self._chunk:
            return self._chunk[idx]
        if self._dir < 0 or idx != self._pos:
            if self._dir < 0:
                return self._decode_chunk_back(idx)
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            self._pos = idx
        if not need and not self._cache_has_room():
            ok = self._cap.grab()
            if ok:
                self._pos += 1
            return None if not ok else False  # False -- пропущено (не кінець)
        ok, img = self._cap.read()
        if not ok:
            return None
        self._pos += 1
        img = self._prepare(img)
        self._remember(idx, img)
        self._decoded = True
        return img

    def _decode_chunk_back(self, idx):
        """Кадр idx при відтворенні назад, якого немає в кеші: декодувати блок [lo, idx] уперед."""
        frame_mb = max(self._frame_mb(), 1e-3)
        n = int(max(4, min(256, self.CHUNK_MB // frame_mb)))
        lo = max(0, idx - n + 1)
        self._chunk = {}
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
        self.reverse_seeks += 1
        for i in range(lo, idx + 1):
            ok, img = self._cap.read()
            if not ok:
                break
            img = self._prepare(img)
            if not self._remember(i, img):
                self._chunk[i] = img
        self._pos = -1  # декодер стоїть усередині блоку -- уперед знову через seek
        if self._cache is not None and idx in self._cache:
            return self._cache[idx]
        return self._chunk.get(idx)

    def _frame_mb(self):
        if self.size is None:
            w, h = self.src_size
            if self.max_width and w > self.max_width:
                w, h = self.max_width, h * self.max_width / w
        else:
            w, h = self.size
        return w * h * 3 / 1e6

    def _cache_has_room(self):
        return self._cache is not None and self._cache_bytes / 1e6 + self._frame_mb() <= self.cache_mb

    def _remember(self, idx, img):
        """Покласти кадр у кеш "pingpong", якщо є місце; True -- покладено."""
        if not self._cache_has_room():
            return False
        self._cache[idx] = img
        self._cache_bytes += img.nbytes
        return True

    def _prepare(self, img):
        if self.crop is not None:
            x0, y0, x1, y1 = self.crop
            img = img[y0:y1, x0:x1]
        if self.max_width and img.shape[1] > self.max_width:
            h = int(round(img.shape[0] * self.max_width / img.shape[1]))
            img = cv2.resize(img, (self.max_width, h), interpolation=cv2.INTER_AREA)
        img = np.ascontiguousarray(img)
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
