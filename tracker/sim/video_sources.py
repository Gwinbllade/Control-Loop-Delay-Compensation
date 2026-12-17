"""Каталог 360-відео для симуляції і їх завантаження (без Qt; вікно -- gui_video360.py).

Джерела -- з огляду docs/VIDEO360.md, розділ 6. Види записів:
    "generate"   -- тестове відео з розміткою (tracker/sim/test360.py), створюється локально;
    "zip_member" -- одне відео з ZIP-архіву на сервері: читається лише центральний
                    каталог і потрібний файл через HTTP Range (Salient360: 502 МБ архів,
                    окремі відео 7–55 МБ), перевіряється CRC32;
    "file"       -- пряме посилання на файл (Wikimedia Commons);
    "page"       -- лише сторінка (набори даних з формою запиту, Google Drive, Hugging Face
                    з входом): завантажувати вручну, потім вибрати файл у GUI.

Файли кладуться у VIDEO_DIR (videos360/ у корені проєкту, у .gitignore). Незавершене
завантаження -- файл .part, після успіху перейменовується.
"""

import os
import re
import struct
import urllib.request
import zlib
from dataclasses import dataclass
from typing import Optional

from .test360 import Cancelled  # спільний виняток скасування для створення і завантаження

VIDEO_DIR = "videos360"
USER_AGENT = "video360-sim/1.0 (research; python-urllib)"
CHUNK = 1 << 20

SALIENT360_ZIP = "https://zenodo.org/records/10650505/files/Video_Stimuli.zip?download=1"
SALIENT360_PAGE = "https://zenodo.org/records/10650505"


@dataclass(frozen=True)
class VideoSource:
    key: str
    title: str
    content: str  # що в кадрі
    kind: str  # generate | zip_member | file | page
    license: str
    page: str
    url: Optional[str] = None
    member: Optional[str] = None  # ім'я файлу в ZIP (zip_member)
    size_mb: Optional[float] = None  # для показу; точний розмір -- з сервера
    static: Optional[bool] = True  # камера нерухома (за джерелом); None -- невідомо
    note: str = ""
    filename: Optional[str] = None  # ім'я локального файлу; None -- з member/url

    @property
    def local_name(self):
        if self.filename:
            return self.filename
        if self.member:
            return _safe_name(self.member.rsplit("/", 1)[-1])
        if self.url:
            return _safe_name(urllib.request.unquote(self.url.split("?")[0].rsplit("/", 1)[-1]))
        return None

    def local_path(self, base=VIDEO_DIR):
        name = self.local_name
        return None if name is None else os.path.join(base, name)

    def downloadable(self):
        return self.kind in ("generate", "zip_member", "file")


def _safe_name(name):
    """Ім'я файлу без шляху і небезпечних символів (з сервера -- не довіряємо)."""
    name = os.path.basename(name.replace("\\", "/"))
    name = re.sub(r"[^\w.\-()]+", "_", name).strip("._") or "video"
    return name[:120]


def _salient(member, content, size_mb):
    return VideoSource(
        key="salient360_" + member.split("_", 1)[0], title=f"Salient360: {member[:-4]}", content=content,
        kind="zip_member", license="CC BY 4.0", page=SALIENT360_PAGE, url=SALIENT360_ZIP,
        member=f"Stimuli/{member}", size_mb=size_mb, static=True,
        note="3840×1920 equirect, 24–30 кадр/с, 20 с; нерухомість камери — за статтею MMSys'18. "
             "Розмітки об'єктів немає (похибки не рахуються). Люди часто нижче горизонту — "
             "підніміть «Нахил горизонту».",
        filename="salient360_" + member)


# Salient360 (MMSys'18): 15 з 19 відео з нерухомою камерою (рухома -- Bar, Cockpit, Touvet,
# UnderwaterPark -- не включено). Що в кадрі -- за назвою і описом набору; перевірити переглядом.
SOURCES = [
    VideoSource(key="test360", title="Тестове відео (синтетичне, з розміткою)",
                content="червона куля над полем; відома правда — похибки рахуються", kind="generate",
                license="власне", page="", size_mb=11, static=True, filename="test360.mp4",
                note="3840×1920, 20 с, куля до ~45 °/с, на 1 с зникає. Створюється локально (~30 с). "
                     "Ціль — «Об'єкт у відео», розмітка підставляється сама."),
    VideoSource(key="test360_bg", title="Тестовий фон (без цілі)",
                content="небо, поле, мітки довготи — для «Віртуального дрона»", kind="generate",
                license="власне", page="", size_mb=6, static=True, filename="test360_bg.mp4",
                note="3840×1920, 10 с, без кулі. Створюється локально."),
    _salient("2_Diner.mp4", "люди в закладі (приміщення)", 14.9),
    _salient("8_Sofa.mp4", "люди в приміщенні", 13.2),
    _salient("11_Abbottsford.mp4", "люди в приміщенні", 13.7),
    _salient("12_TeatroRegioTorino.mp4", "театр, люди", 13.3),
    _salient("1_PortoRiverside.mp4", "набережна, люди", 17.5),
    _salient("7_GazaFishermen.mp4", "рибалки, вулиця", 18.8),
    _salient("10_Cows.mp4", "корови", 19.9),
    _salient("16_Turtle.mp4", "черепаха (під водою)", 37.1),
    _salient("6_DroneFlight.mp4", "сцена з дроном (вміст не перевірено)", 37.9),
    _salient("13_Fountain.mp4", "фонтан", 33.5),
    _salient("14_Warship.mp4", "військовий корабель", 14.5),
    _salient("4_Ocean.mp4", "океан", 33.4),
    _salient("5_Waterpark.mp4", "аквапарк, люди", 54.0),
    _salient("9_MattSwift.mp4", "музикант / виступ", 15.9),
    _salient("3_PlanEnergyBioLab.mp4", "лабораторія", 6.6),
    VideoSource(key="commons_bled", title="Commons: Bled Lake timelapse (Словенія)",
                content="озеро, ліс, стежка; люди проходять (таймлапс — швидко)", kind="file",
                license="CC BY 3.0",
                page="https://commons.wikimedia.org/wiki/File:Video_360%C2%B0._Timelapse._Bled_Lake_in_Slovenia..webm",
                url="https://upload.wikimedia.org/wikipedia/commons/e/e9/Video_360%C2%B0._Timelapse._"
                    "Bled_Lake_in_Slovenia..webm",
                size_mb=17, static=True, filename="commons_bled_lake_timelapse.webm",
                note="3840×1920 WebM, 30 кадр/с, 8.5 с; автор Fabio Casati (YouTube), 2018. Камера на "
                     "штативі, горизонт рівний (перевірено за кадрами). Небо й дерева — фон для "
                     "«Віртуального дрона»; люди на стежці рухаються з прискоренням таймлапсу."),
    VideoSource(key="commons_chicago", title="Commons: Chicago Women's March (2017)",
                content="натовп людей на вулиці", kind="file", license="CC BY 3.0",
                page="https://commons.wikimedia.org/wiki/File:360_degree_video,_view_in_app_-_2017.Jan.21_-"
                     "_Chicago_Women%27s_March.webm",
                url="https://upload.wikimedia.org/wikipedia/commons/2/2c/360_degree_video%2C_view_in_app_-_"
                    "2017.Jan.21_-_Chicago_Women%27s_March.webm",
                size_mb=295, static=None, filename="commons_chicago_womens_march.webm",
                note="3840×1920 WebM, 1:46. Чи камера нерухома — перевірити переглядом."),
    VideoSource(key="commons_lotte", title="Commons: Lotte Tower Fireworks",
                content="феєрверк у небі", kind="file", license="CC BY 3.0",
                page="https://commons.wikimedia.org/wiki/File:360VR_Lotte_Tower_Grand_Opening_Fireworks"
                     "(South_korea).webm",
                url="https://upload.wikimedia.org/wikipedia/commons/0/0c/360VR_Lotte_Tower_Grand_Opening_"
                    "Fireworks%28South_korea%29.webm",
                size_mb=839, static=None, filename="commons_lotte_fireworks.webm",
                note="4096×2048 WebM, 12 хв. Великий файл."),
    VideoSource(key="cvip360", title="CVIP360 (пішоходи з рамками)", content="2–4 пішоходи, 1–10 м",
                kind="page", license="лише дослідження",
                page="https://drive.google.com/drive/folders/1LMPW3HJHtqMGcIFXFo74x3t0Kh2REuoS",
                size_mb=7000, static=None,
                note="Google Drive, 4 частини RAR ≈ 7 ГБ; > 50 тис. рамок на equirect-кадрах. "
                     "Стаття: https://pmc.ncbi.nlm.nih.gov/articles/PMC8404929/"),
    VideoSource(key="360vot", title="360VOT / 360VOTS (трекінг, 32 класи)",
                content="пішохід, дрон, літак, птах, авто…", kind="page", license="CC BY-NC-SA 4.0",
                page="https://360vot.hkustvgd.com/download", size_mb=58500, static=False,
                note="Форма запиту; кадри-зображення 3840×1920; камера здебільшого рухається "
                     "(статичні — за 360VOT_attribute.xlsx)."),
    VideoSource(key="360x", title="360+x (сцени з людьми)", content="люди, 28 типів сцен", kind="page",
                license="CC BY-NC-SA 4.0", page="https://huggingface.co/datasets/quchenyuan/360x_dataset_HR",
                static=True, note="5760×2880, камера нерухома; Hugging Face з входом."),
    VideoSource(key="commons_cat", title="Wikimedia Commons: усі 360-відео", content="різне", kind="page",
                license="різні CC", page="https://commons.wikimedia.org/wiki/Category:360-degree_videos",
                static=None, note="~64 файли WebM; завантажити вручну і вибрати файл у GUI."),
]


def find(key):
    return next(s for s in SOURCES if s.key == key)


# ---- HTTP ----
def _request(url, start=None, end=None):
    headers = {"User-Agent": USER_AGENT}
    if start is not None:
        headers["Range"] = f"bytes={start}-" + ("" if end is None else str(end))
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def _get_range(url, start, end):
    with _request(url, start, end) as r:
        if r.status != 206:
            raise RuntimeError("Сервер не підтримує завантаження частинами (HTTP Range).")
        return r.read(), r.headers.get("Content-Range", "")


def _zip_entry(url, member):
    """(зміщення даних, стиснутий розмір, розмір, метод, crc32) файлу member у віддаленому ZIP."""
    _, content_range = _get_range(url, 0, 0)
    total = int(content_range.rsplit("/", 1)[1])
    tail, _ = _get_range(url, max(0, total - 65557), total - 1)
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise RuntimeError("Не знайдено кінець центрального каталогу ZIP.")
    cd_size, cd_off = struct.unpack("<II", tail[i + 12:i + 20])
    if cd_off == 0xFFFFFFFF:
        raise RuntimeError("ZIP64 не підтримується.")
    cd, _ = _get_range(url, cd_off, cd_off + cd_size - 1)
    pos = 0
    while pos + 46 <= len(cd) and cd[pos:pos + 4] == b"PK\x01\x02":
        method, = struct.unpack("<H", cd[pos + 10:pos + 12])
        crc, csize, usize = struct.unpack("<III", cd[pos + 16:pos + 28])
        n, m, k = struct.unpack("<HHH", cd[pos + 28:pos + 34])
        local_off, = struct.unpack("<I", cd[pos + 42:pos + 46])
        name = cd[pos + 46:pos + 46 + n].decode("utf-8", "replace")
        if name == member:
            head, _ = _get_range(url, local_off, local_off + 29)
            ln, lm = struct.unpack("<HH", head[26:30])
            return local_off + 30 + ln + lm, csize, usize, method, crc
        pos += 46 + n + m + k
    raise RuntimeError(f"У архіві немає {member}.")


def _stream(response, out, total, progress, cancel, transform=None):
    done = 0
    crc = 0
    while True:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        chunk = response.read(CHUNK)
        if not chunk:
            break
        done += len(chunk)
        data = transform(chunk) if transform else chunk
        crc = zlib.crc32(data, crc)
        out.write(data)
        if progress is not None and total:
            progress(min(done / total, 1.0))
    return crc


def download(source, base=VIDEO_DIR, progress=None, cancel=None):
    """Завантажує джерело (zip_member | file) у base; повертає локальний шлях."""
    os.makedirs(base, exist_ok=True)
    path = source.local_path(base)
    part = path + ".part"
    try:
        with open(part, "wb") as out:
            if source.kind == "zip_member":
                data_off, csize, usize, method, crc_expected = _zip_entry(source.url, source.member)
                if method not in (0, 8):
                    raise RuntimeError(f"Метод стиснення ZIP {method} не підтримується.")
                dec = zlib.decompressobj(-15) if method == 8 else None
                with _request(source.url, data_off, data_off + csize - 1) as r:
                    crc = _stream(r, out, csize, progress, cancel, dec.decompress if dec else None)
                if dec is not None:
                    tail = dec.flush()
                    crc = zlib.crc32(tail, crc)
                    out.write(tail)
                if crc != crc_expected or out.tell() != usize:
                    raise RuntimeError("Файл пошкоджено під час завантаження (CRC32 не збігся).")
            elif source.kind == "file":
                with _request(source.url) as r:
                    total = int(r.headers.get("Content-Length") or 0)
                    _stream(r, out, total, progress, cancel)
            else:
                raise ValueError(f"{source.title}: автоматичне завантаження неможливе ({source.kind}).")
        os.replace(part, path)
    except BaseException:
        if os.path.exists(part):
            os.remove(part)
        raise
    return path


def obtain(source, base=VIDEO_DIR, progress=None, cancel=None):
    """Завантажує або створює (generate) відео; повертає (шлях відео, шлях розмітки | None)."""
    if source.kind == "generate":
        from . import test360
        if source.key == "test360":
            return test360.generate(source.local_path(base), progress=progress, cancel=cancel)
        return test360.generate(source.local_path(base), duration=10.0, target=False,
                                progress=progress, cancel=cancel)
    return download(source, base, progress, cancel), None


def local_files(source, base=VIDEO_DIR):
    """(відео, розмітка) на диску або (None, None), якщо ще не завантажено."""
    path = source.local_path(base)
    if path is None or not os.path.isfile(path):
        return None, None
    truth = os.path.splitext(path)[0] + "_truth.csv"
    return path, truth if os.path.isfile(truth) else None
