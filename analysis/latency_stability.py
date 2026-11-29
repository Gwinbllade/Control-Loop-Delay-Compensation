"""Аналіз стійкості (docs/LATENCY_COMPENSATION.md, розділ 4.6, табл. 4.1, рис. 1) паразитного контуру через похибку часової прив'язки ε = τ_cam − τ̂_cam.

Лінеаризована неперервна модель (розділ 4.6 документа):
  привід      θ = G(s)·u,  G = e^{−D s}/(τ s + 1)
  регулятор   s·u = K(φ* − u) + k_ff·ω*
  вимірювання φ_m = φ(t − τ_cam) + ε·θ̇           (залишок власного руху камери)
  фільтр CV   φ̂ = Hp·φ_m,  ω̂ = Hv·φ_m,  Hp = (k1 s + k2)/(s² + k1 s + k2), Hv = k2 s/(...)
              k1 = √2·ωn, k2 = ωn², ωn = (q/R)^{1/4} (стаціонарний фільтр Калмана)
  прогноз     φ* = φ̂ + H·ω̂,  ω* = ω̂
Петля:  L(s) = ε·s·G(s)·[K(Hp + H·Hv) + k_ff·Hv] / (s + K);  характеристичне рівняння 1 − L = 0.
Критичне ε (для кожного знака) -- найменше |ε|, при якому годограф L(jω) охоплює +1.

    python analysis/latency_stability.py [вихідний.json]
"""
import json
import sys

import numpy as np

D, TAU, K = 0.05, 0.05, 8.0
w = np.logspace(-1, 3, 20000)
s = 1j * w


def loop0(H, kff, wn, filt=True):
    G = np.exp(-D * s) / (TAU * s + 1)
    if filt:
        k1, k2 = np.sqrt(2) * wn, wn ** 2
        den = s ** 2 + k1 * s + k2
        Hp, Hv = (k1 * s + k2) / den, k2 * s / den
    else:
        Hp, Hv = 1.0 + 0 * s, 0 * s
    return s * G * (K * (Hp + H * Hv) + kff * Hv) / (s + K)


def eps_crit(L0):
    """Найменше ε > 0 і найменше |ε| при ε < 0, за яких ε·L0(jω) проходить через +1."""
    im = np.imag(L0)
    idx = np.where(np.sign(im[:-1]) != np.sign(im[1:]))[0]
    re = np.real(L0[idx])
    pos = re[re > 0]
    neg = re[re < 0]
    e_pos = 1.0 / pos.max() if len(pos) else np.inf
    e_neg = 1.0 / (-neg.min()) if len(neg) else np.inf
    return e_pos, e_neg


cases = {
    "реактивний (без фільтра, H=0)": dict(H=0.0, kff=0.0, wn=0, filt=False),
    "прогноз H=0.25 с, без ff, ωn=6": dict(H=0.25, kff=0.0, wn=6.0),
    "TA-IMM-FF: H=0.18, ff=1, ωn=6 (R мале)": dict(H=0.18, kff=1.0, wn=6.0),
    "TA-IMM-FF: H=0.18, ff=1, ωn=1.7 (R+(σ_τ θ̇)², θ̇=50°/с)": dict(H=0.18, kff=1.0, wn=1.7),
    "маневр (Зінгер), ωn=15, H=0.18, ff=1": dict(H=0.18, kff=1.0, wn=15.0),
}
out = {}
for name, c in cases.items():
    ep, en = eps_crit(loop0(**c))
    out[name] = {"eps_pos_ms": ep * 1000, "eps_neg_ms": en * 1000}
    print(f"{name:60s}  ε+ = {ep * 1000:7.1f} мс   ε− = {en * 1000:7.1f} мс")

# Залежність ε_crit від ωn для TA-IMM-FF.
wns = np.linspace(0.5, 25, 50)
curve = {"wn": wns.tolist(), "ff": [], "noff": []}
for wn in wns:
    curve["ff"].append(min(eps_crit(loop0(0.18, 1.0, wn))) * 1000)
    curve["noff"].append(min(eps_crit(loop0(0.25, 0.0, wn))) * 1000)
json.dump({"cases": out, "curve": curve}, open(sys.argv[1] if len(sys.argv) > 1 else "stability.json", "w",
                                               encoding="utf-8"), ensure_ascii=False, indent=1)
