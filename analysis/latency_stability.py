"""Stability analysis (docs/LATENCY_COMPENSATION.md, section 4.6, table 4.1, fig. 1) of the parasitic loop through the time alignment error ε = τ_cam − τ̂_cam.

Linearized continuous model (section 4.6 of the document):
  actuator     θ = G(s)·u,  G = e^{−D s}/(τ s + 1)
  controller   s·u = K(φ* − u) + k_ff·ω*
  measurement  φ_m = φ(t − τ_cam) + ε·θ̇           (residual of the camera's own motion)
  CV filter    φ̂ = Hp·φ_m,  ω̂ = Hv·φ_m,  Hp = (k1 s + k2)/(s² + k1 s + k2), Hv = k2 s/(...)
              k1 = √2·ωn, k2 = ωn², ωn = (q/R)^{1/4} (steady-state Kalman filter)
  prediction   φ* = φ̂ + H·ω̂,  ω* = ω̂
Loop:  L(s) = ε·s·G(s)·[K(Hp + H·Hv) + k_ff·Hv] / (s + K);  characteristic equation 1 − L = 0.
Critical ε (for each sign) -- the smallest |ε| at which the locus L(jω) encircles +1.

    python analysis/latency_stability.py [output.json]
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
    """The smallest ε > 0 and the smallest |ε| with ε < 0 at which ε·L0(jω) passes through +1."""
    im = np.imag(L0)
    idx = np.where(np.sign(im[:-1]) != np.sign(im[1:]))[0]
    re = np.real(L0[idx])
    pos = re[re > 0]
    neg = re[re < 0]
    e_pos = 1.0 / pos.max() if len(pos) else np.inf
    e_neg = 1.0 / (-neg.min()) if len(neg) else np.inf
    return e_pos, e_neg


cases = {
    "reactive (no filter, H=0)": dict(H=0.0, kff=0.0, wn=0, filt=False),
    "prediction H=0.25 s, no ff, ωn=6": dict(H=0.25, kff=0.0, wn=6.0),
    "TA-IMM-FF: H=0.18, ff=1, ωn=6 (small R)": dict(H=0.18, kff=1.0, wn=6.0),
    "TA-IMM-FF: H=0.18, ff=1, ωn=1.7 (R+(σ_τ θ̇)², θ̇=50°/s)": dict(H=0.18, kff=1.0, wn=1.7),
    "maneuver (Singer), ωn=15, H=0.18, ff=1": dict(H=0.18, kff=1.0, wn=15.0),
}
out = {}
for name, c in cases.items():
    ep, en = eps_crit(loop0(**c))
    out[name] = {"eps_pos_ms": ep * 1000, "eps_neg_ms": en * 1000}
    print(f"{name:60s}  ε+ = {ep * 1000:7.1f} ms   ε− = {en * 1000:7.1f} ms")

# Dependence of ε_crit on ωn for TA-IMM-FF.
wns = np.linspace(0.5, 25, 50)
curve = {"wn": wns.tolist(), "ff": [], "noff": []}
for wn in wns:
    curve["ff"].append(min(eps_crit(loop0(0.18, 1.0, wn))) * 1000)
    curve["noff"].append(min(eps_crit(loop0(0.25, 0.0, wn))) * 1000)
json.dump({"cases": out, "curve": curve}, open(sys.argv[1] if len(sys.argv) > 1 else "stability.json", "w",
                                               encoding="utf-8"), ensure_ascii=False, indent=1)
