"""Registries of the swappable pipeline components: detectors, predictors, target selectors.

A new approach is added as a new file in the corresponding package without changes in
other modules:

    from ..registry import ...           # package registry, e.g. DETECTORS
    @DETECTORS.register("yolo_person", title="YOLO: people", tip="...", sim_ok=False)
    class YoloPersonDetector(Detector): ...

On import the package calls REGISTRY.discover(__name__, __path__), i.e.
imports all of its modules, and the decorators register the classes. After that
the component appears in main.py (--detector, --predictor ...), in the GUI and in
experiments.py.

meta -- arbitrary descriptive fields. Commonly used:
    title   -- name for the GUI;
    tip     -- tooltip for the GUI;
    sim_ok  -- (detectors) whether it makes sense in the simulation; False -- the GUI warns;
    mode, filter -- (predictors) aiming mode and filter from the experiment spec.
"""

import importlib
import pkgutil


class Registry:
    def __init__(self, kind):
        self.kind = kind  # "detector", "predictor", ... -- for messages
        self._items = {}  # name -> (factory, meta)
        self.failed = {}  # module -> import error text (e.g. no ultralytics)

    def register(self, name, **meta):
        """Class (or factory) decorator. Registering the same name again is an error."""
        def deco(factory):
            if name in self._items and self._items[name][0] is not factory:
                raise ValueError(f"{self.kind} '{name}' is already registered")
            meta.setdefault("title", name)
            meta.setdefault("tip", (factory.__doc__ or "").strip().split("\n")[0])
            self._items[name] = (factory, dict(meta))
            return factory
        return deco

    def add(self, name, factory, **meta):
        """The same as register, but without a decorator (for generated combinations)."""
        return self.register(name, **meta)(factory)

    def create(self, name, **params):
        if name not in self._items:
            raise KeyError(f"unknown {self.kind} '{name}'; available: {', '.join(self.names())}")
        return self._items[name][0](**params)

    def names(self, **where):
        """Names in registration order; where -- selection by meta (e.g. mode='pred_ang')."""
        return [n for n, (_, m) in self._items.items()
                if all(m.get(k) == v for k, v in where.items())]

    def meta(self, name):
        return dict(self._items[name][1])

    def factory(self, name):
        return self._items[name][0]

    def __contains__(self, name):
        return name in self._items

    def discover(self, package_name, package_path):
        """Imports all modules of the package so that the register decorators fire.

        A module that fails to import (missing optional dependency) is only
        recorded in failed -- the remaining components work.
        """
        for info in pkgutil.iter_modules(package_path):
            if info.name.startswith("_"):
                continue
            full = f"{package_name}.{info.name}"
            try:
                importlib.import_module(full)
            except Exception as exc:  # noqa: BLE001 -- no plugin error should bring the system down
                self.failed[full] = f"{type(exc).__name__}: {exc}"
                print(f"Warning: {self.kind} from module {full} is unavailable -- {self.failed[full]}")


def parse_params(items):
    """['k=v', ...] from the command line -> dict; values -- int/float/bool if they look like it."""
    out = {}
    for item in items or ():
        if "=" not in item:
            raise ValueError(f"parameter '{item}' must be in the format key=value")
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
