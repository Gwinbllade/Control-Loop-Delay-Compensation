"""Віртуальна камера трекера: рендерить сцену з орієнтацією, яку задають кути серво.

Підміняє USB-камеру (duck-typing як tracker.camera.Camera: read(), close()).
Орієнтацію бере з драйвера: VirtualServoDriver.true_angles_at (справжній
кут без шуму вимірювання) або angles_at будь-якого драйвера, напр.
SerialServoDriver з реальними серво (HIL). Якщо вимірювань немає --
остання надіслана команда, а до першої команди -- домашня позиція.

Фон -- або програмна 3D-сцена (Scene), або 360-відео (SimParams.video_path,
tracker/sim/panorama.py, docs/VIDEO360.md): кадр трекера -- перспективна
проєкція панорами на поточні кути. Ціль -- віртуальний дрон поверх фону
(video_target="drone") або об'єкт у самому відео (video_target="video";
правда -- з розмітки video_truth, без неї phi_ref порожній).
"""

import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from .. import clock
from . import settings
from .render import Mesh, PinholeCamera, Renderer
from .panorama import EquirectProjector, EquirectVideo, VideoTruth, lonlat_to_vector
from .scene import DISTRACTOR_COLORS, Scene, drone_mesh
from .trajectory import make_distractors, make_trajectory, reference_angles


@dataclass(frozen=True)
class SimParams:
    """Параметри симуляції (CLI --sim-*, ліва панель GUI)."""

    width: int = settings.DEFAULT_RES[0]
    height: int = settings.DEFAULT_RES[1]
    hfov_deg: float = settings.DEFAULT_HFOV_DEG
    fps: float = settings.DEFAULT_FPS
    distance_m: float = settings.DEFAULT_DISTANCE_M
    speed_m_s: float = settings.DEFAULT_SPEED_M_S
    height_m: float = settings.DEFAULT_HEIGHT_M
    target_size_m: float = settings.DEFAULT_TARGET_SIZE_M
    latency_s: float = settings.DEFAULT_LATENCY_S
    # Додаткові червоні дрони-відволікачі, 0..8 (trajectory.distractor_specs) -- для селектора memory.
    distractors: int = 0
    # None -- фіксований набір (перші 3 -- DISTRACTOR_SPECS); число -- випадкова генерація з цим seed.
    distractor_seed: Optional[int] = None
    # ---- 360-відео як фон (docs/VIDEO360.md); None -- програмна 3D-сцена ----
    video_path: Optional[str] = None
    # "drone" -- віртуальний дрон за сценарієм поверх відео (правда точна);
    # "video" -- ціль -- об'єкт у самому відео (дрон не малюється, сценарій не діє).
    video_target: str = "drone"
    # Прив'язка відео до світу: «перед» відео (центр кадру equirect) дивиться на
    # yaw = video_yaw_deg (додатний -- ліворуч); pitch/roll -- вирівнювання горизонту.
    video_yaw_deg: float = 0.0
    video_pitch_deg: float = 0.0
    video_roll_deg: float = 0.0
    video_start_s: float = 0.0  # з якої секунди відео починати
    # Що в кінці відео: "restart" -- з початку, "pingpong" -- туди-назад (кожен другий повтор
    # у зворотному напрямку), "off" -- лишається останній кадр (True/False -- як restart/off).
    video_loop: str = "restart"
    video_truth: Optional[str] = None  # CSV розмітки цілі (panorama.VideoTruth), для video_target="video"
    video_max_width: Optional[int] = None  # зменшити панораму до цієї ширини, px

    @property
    def video_is_target(self):
        """Ціль -- об'єкт у 360-відео (не віртуальний дрон)."""
        return bool(self.video_path) and self.video_target == "video"

    def with_(self, **kw):
        return replace(self, **kw)


class SimCamera:
    """Джерело кадрів із віртуальної сцени.

    read() тримає частоту params.fps і повертає (кадр BGR, t_cap), де
    t_cap = clock.now() у момент повернення. Кадр показує сцену в момент
    t_display = t_cap − latency_s: і ціль, і орієнтацію камери (кут серво
    з driver на той самий момент). Так імітується затримка камери --
    кадр "знято" раніше, ніж отримано.

    last_truth (dict | None) -- правда про останній кадр:
        t_display   момент, який показує кадр (clock.now()-шкала), с;
        t_cap       час, повернутий read();
        scen_frame  номер кадру сценарію (з 0);
        x_screen_px, y_screen_px  точна проєкція центру цілі, px (None -- поза кадром);
        phi_ref_p, phi_ref_t      кути серво (0–180°), при яких ціль точно в центрі;
        visible     1/0 -- чи намальовано ціль (0 у фазах зникнення C5);
        segment     мітка фази сценарію (див. trajectory.py);
        x_world, y_world, z_world  положення центру цілі, м;
        cam_pan, cam_tilt          кути серво, з якими відрендерено кадр;
        video_t     час показаного кадру 360-відео від його початку, с (None -- без відео);
        d<i>_x_px, d<i>_y_px       проєкція центру i-го відволікача (i = 1..distractors),
                                   None -- його не видно (ще не з'явився або поза кадром).
    """

    TRAIL_S = 6.0  # скільки секунд траєкторії тримати для оглядової сцени

    def __init__(self, driver, scenario=settings.DEFAULT_SCENARIO, params=None, home=settings.SIM_HOME):
        self.params = params or SimParams()
        self.scenario = scenario
        self._driver = driver
        self._home = home
        p = self.params
        self.trajectory = make_trajectory(scenario, p.distance_m, p.speed_m_s, p.height_m)
        self.scene = Scene()
        self.camera = PinholeCamera(p.width, p.height, p.hfov_deg, settings.pivot_position())
        self.video = self.projector = self.truth = None
        if p.video_path:
            # Фон -- панорама: земля і декорації програмної сцени не малюються.
            self.renderer = Renderer(None)
            self.video = EquirectVideo(p.video_path, p.video_start_s, p.video_loop, p.video_max_width,
                                       cache_mb=settings.VIDEO_CACHE_MB)
            self.projector = EquirectProjector(p.width, p.height, p.hfov_deg, p.video_yaw_deg,
                                               p.video_pitch_deg, p.video_roll_deg)
            try:
                if p.video_truth and p.video_is_target:
                    self.truth = VideoTruth(p.video_truth, fps=self.video.fps, pano_size=self.video.src_size)
            except BaseException:
                self.video.close()
                raise
        else:
            self.renderer = Renderer(self.scene.ground)
        self._drone = Mesh.merge(drone_mesh(p.target_size_m))
        self.distractors = make_distractors(scenario, p.distractors, p.distance_m, p.speed_m_s, p.height_m,
                                            seed=p.distractor_seed)
        self._distractor_meshes = [
            Mesh.merge(drone_mesh(p.target_size_m * d.spec.scale, DISTRACTOR_COLORS[d.spec.shade]))
            for d in self.distractors]
        self._interval = 1.0 / p.fps
        self._next_due = None
        self._t0 = None
        self.frame_index = 0
        self.last_truth = None
        self.last_render_s = 0.0  # тривалість останнього рендеру, с
        self._lock = threading.Lock()
        self._trail = deque()
        self._state = None

    # ---- інтерфейс камери ----
    def read(self):
        now = clock.now()
        if self._next_due is not None and now < self._next_due:
            time.sleep(self._next_due - now)
        t_cap = clock.now()
        if self._next_due is None or t_cap - self._next_due > self._interval:
            self._next_due = t_cap  # відстали більше ніж на кадр -- не наздоганяємо
        self._next_due += self._interval
        t_display = t_cap - self.params.latency_s
        if self._t0 is None:
            self._t0 = t_display  # сценарій починається з першого кадру
        t_scen = max(0.0, t_display - self._t0)
        pan, tilt = self._servo_angles(t_display)
        yaw, pitch = settings.map_servo_to_camera(pan, tilt)
        self.camera.set_pose(settings.pivot_position(), yaw, pitch)
        start = clock.now()
        video_t = background = None
        if self.video is not None:
            video_t, pano = self.video.frame_at(t_scen)
            background = self.projector.render(pano, yaw, pitch)

        if self.params.video_is_target:
            pos, visible, segment = self._video_target(video_t)
            meshes = []
        else:
            sample = self.trajectory.sample(t_scen, self.frame_index)
            pos, visible, segment = sample.pos, sample.visible, sample.segment
            meshes = [] if background is not None else [self.scene.static]
            if visible:
                meshes.append(self._drone.transformed(offset=pos))
        others = [d.sample(t_scen, self.frame_index) for d in self.distractors]
        for d, mesh in zip(others, self._distractor_meshes):
            if d.visible:
                meshes.append(mesh.transformed(offset=d.pos))
        frame = self.renderer.render(self.camera, meshes, img=background)
        self.last_render_s = clock.now() - start

        xy = None if pos is None else self._on_screen(pos)
        ref_p, ref_t = (None, None) if pos is None else reference_angles(pos)
        self.last_truth = {
            "t_display": t_display, "t_cap": t_cap, "scen_frame": self.frame_index,
            "x_screen_px": None if xy is None else xy[0], "y_screen_px": None if xy is None else xy[1],
            "phi_ref_p": ref_p, "phi_ref_t": ref_t, "visible": int(visible),
            "segment": segment, "x_world": None if pos is None else pos[0],
            "y_world": None if pos is None else pos[1], "z_world": None if pos is None else pos[2],
            "cam_pan": pan, "cam_tilt": tilt, "video_t": video_t,
        }
        for i, d in enumerate(others, 1):
            dxy = self._on_screen(d.pos) if d.visible else None
            self.last_truth[f"d{i}_x_px"] = None if dxy is None else dxy[0]
            self.last_truth[f"d{i}_y_px"] = None if dxy is None else dxy[1]
        with self._lock:
            if pos is not None:
                self._trail.append((t_scen, *pos))
            while self._trail and t_scen - self._trail[0][0] > self.TRAIL_S:
                self._trail.popleft()
            self._state = {"t_scen": t_scen, "target_pos": None if pos is None else np.array(pos, float),
                           "visible": visible, "segment": segment, "video_t": video_t,
                           "cam_angles": (pan, tilt),
                           # Для оглядової сцени: положення, розмір відносно цілі, колір, видимість.
                           "distractors": [{"pos": np.array(d.pos, float), "scale": dt.spec.scale,
                                            "color": DISTRACTOR_COLORS[dt.spec.shade], "visible": d.visible}
                                           for d, dt in zip(others, self.distractors)]}
        self.frame_index += 1
        return frame, t_cap

    def close(self):
        if self.video is not None:
            self.video.close()

    def _video_target(self, video_t):
        """Ціль у 360-відео: (положення, видимість, фаза) за розміткою.

        Відстані розмітка не дає: точка ставиться на сферу радіуса distance_m
        навколо центру обертання -- для phi_ref важливий лише напрям, а для
        оглядової сцени -- умовна відстань. Без розмітки -- (None, 1, "video"):
        правди немає, видимість невідома (метрики похибки не рахуються).
        """
        if self.truth is None:
            return None, True, "video"
        lonlat = self.truth.at(video_t)
        if lonlat is None:
            return None, False, "hidden"
        d = lonlat_to_vector(lonlat[0], lonlat[1], self.projector.vbasis)
        pos = tuple(float(c) for c in np.asarray(settings.pivot_position()) + d * self.params.distance_m)
        return pos, True, "video"

    def _on_screen(self, pos):
        """Проєкція точки на кадр трекера, px; None -- поза кадром або позаду камери."""
        xy = self.camera.project(pos)
        if xy is not None and not (0 <= xy[0] < self.params.width and 0 <= xy[1] < self.params.height):
            return None
        return xy

    # ---- для оглядової сцени ----
    def scene_state(self):
        """Знімок стану для GUI: час сценарію, ціль, орієнтація камери, слід траєкторії."""
        with self._lock:
            if self._state is None:
                return None
            state = dict(self._state)
            state["trail"] = np.array([p[1:] for p in self._trail], float).reshape(-1, 3)
        return state

    def _servo_angles(self, t):
        drv = self._driver
        getter = getattr(drv, "true_angles_at", None) or drv.angles_at
        angles = getter(t)
        if angles is not None:
            return angles
        # Без вимірювань: остання команда драйвера (VirtualServoDriver.last_command,
        # SerialServoDriver._last_sent), інакше -- домашня позиція.
        cmd = getattr(drv, "last_command", None) or getattr(drv, "_last_sent", None)
        return tuple(cmd) if cmd is not None else self._home
