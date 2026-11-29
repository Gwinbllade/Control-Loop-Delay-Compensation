"""Реєстри змінних компонентів конвеєра: детекторів, предикторів, селекторів цілі.

Новий підхід додається новим файлом у відповідному пакеті без змін в
інших модулях:

    from ..registry import ...           # реєстр пакета, напр. DETECTORS
    @DETECTORS.register("yolo_person", title="YOLO: люди", tip="...", sim_ok=False)
    class YoloPersonDetector(Detector): ...

Пакет під час імпорту викликає REGISTRY.discover(__name__, __path__), тобто
імпортує всі свої модулі, і декоратори реєструють класи. Після цього
компонент з'являється в main.py (--detector, --predictor ...), у GUI і в
experiments.py.

meta -- довільні описові поля. Загальновживані:
    title   -- назва для GUI;
    tip     -- підказка для GUI;
    sim_ok  -- (детектори) чи має сенс у симуляції; False -- GUI попереджає;
    mode, filter -- (предиктори) режим наведення і фільтр з ТЗ експериментів.
"""

import importlib
import pkgutil


class Registry:
    def __init__(self, kind):
        self.kind = kind  # "детектор", "предиктор", ... -- для повідомлень
        self._items = {}  # name -> (factory, meta)
        self.failed = {}  # модуль -> текст помилки імпорту (напр. немає ultralytics)

    def register(self, name, **meta):
        """Декоратор класу (або фабрики). Повторна реєстрація того самого імені -- помилка."""
        def deco(factory):
            if name in self._items and self._items[name][0] is not factory:
                raise ValueError(f"{self.kind} '{name}' уже зареєстровано")
            meta.setdefault("title", name)
            meta.setdefault("tip", (factory.__doc__ or "").strip().split("\n")[0])
            self._items[name] = (factory, dict(meta))
            return factory
        return deco

    def add(self, name, factory, **meta):
        """Те саме, що register, але без декоратора (для згенерованих комбінацій)."""
        return self.register(name, **meta)(factory)

    def create(self, name, **params):
        if name not in self._items:
            raise KeyError(f"невідомий {self.kind} '{name}'; є: {', '.join(self.names())}")
        return self._items[name][0](**params)

    def names(self, **where):
        """Імена в порядку реєстрації; where -- відбір за meta (напр. mode='pred_ang')."""
        return [n for n, (_, m) in self._items.items()
                if all(m.get(k) == v for k, v in where.items())]

    def meta(self, name):
        return dict(self._items[name][1])

    def factory(self, name):
        return self._items[name][0]

    def __contains__(self, name):
        return name in self._items

    def discover(self, package_name, package_path):
        """Імпортує всі модулі пакета, щоб спрацювали декоратори register.

        Модуль, що не імпортується (немає необов'язкової залежності), лише
        записується у failed -- решта компонентів працює.
        """
        for info in pkgutil.iter_modules(package_path):
            if info.name.startswith("_"):
                continue
            full = f"{package_name}.{info.name}"
            try:
                importlib.import_module(full)
            except Exception as exc:  # noqa: BLE001 -- будь-яка помилка плагіна не має валити систему
                self.failed[full] = f"{type(exc).__name__}: {exc}"
                print(f"Увага: {self.kind} з модуля {full} недоступний -- {self.failed[full]}")


def parse_params(items):
    """['k=v', ...] з командного рядка -> dict; значення -- int/float/bool, якщо схоже."""
    out = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"параметр '{item}' має бути у форматі ключ=значення")
        key, value = item.split("=", 1)
        out[key.strip()] = _convert(value.strip())
    return out


def _convert(text):
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text
