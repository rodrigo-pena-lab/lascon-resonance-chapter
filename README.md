# Code for "Modeling Frequency-Dependent Neuronal Interactions"

Companion code for the chapter by L. Knowles, C. C. Ceballos, A. Shepard and R. Pena.
It reproduces every computational figure of the chapter and lets you change the
model parameters to see how resonance, slope conductance and impedance respond.

## Contents

| File | What it does |
|---|---|
| `resonance_model.py` | The models (leak + I_h, leak + I_NaP), the linearized impedance (Eq. 1.26), the resonance condition and closed-form f_res (Eqs. 1.28–1.29), the ZAP stimulus with the correct phase (Eqs. 1.22–1.23), simulations, and the Z+/Z- envelope analysis (Eq. 1.24). |
| `explore_resonance.ipynb` | Student notebook: conductances, impedance, f_res(V0) and Q(V0), ZAP and Z±, negative slope conductance and non-decaying EPSPs, amplification of resonance. Cells marked **Try this** invite parameter changes. |

## Requirements

Python ≥ 3.9 with `numpy`; `matplotlib` and Jupyter for the notebook and the recipes below.

```bash
pip install numpy matplotlib jupyter
jupyter notebook explore_resonance.ipynb
```

Keep `resonance_model.py` in the same folder as the notebook (or on your `PYTHONPATH`).

---

## Which function generates which figure

Figure numbers refer to the revised chapter. "Notebook" gives the section of
`explore_resonance.ipynb` that reproduces the figure. Where the notebook doesn't cover a
figure, or uses different settings from the chapter, use the recipe in the next section,
which reproduces the chapter figure exactly.

| Fig. | What it shows | Functions used | Notebook |
|---|---|---|---|
| 1 | Neuron schematic and equivalent circuits | none (schematic drawing) | none |
| 2 | (a) Sag and rebound with I_h; (b) amplification by I_NaP | `simulate` (`"passive"`, `"ih"`, `"nap"`), `holding_current` | none, see recipe |
| 3 | (a) I–V relations of the leak, I_NaP and their sum; (b) total slope conductance G^S and V* | `m_inf`, `inap_slope` | §5 (computes G^S and V*, no plot); see recipe |
| 4 | EPSPs below, at and above V* | `alpha_epsc`, `simulate` (`"nap"`), `inap_slope` | §5 |
| 5 | Integration vs. coincidence detection (τ_m = 8 and 40 ms) | `alpha_epsc`, `simulate` (`"passive"`, with a modified `gL`) | none, see recipe |
| 6 | Parallel RLC impedance and susceptance | none (analytic, normalized units) | none, see recipe |
| 7 | ZAP current and responses, passive vs. + I_h (A = 50 pA) | `zap_current`, `simulate` (`"passive"`, `"ih"`), `resonance_condition` | §4 shows the I_h response at A = 100 pA; see recipe |
| 8 | Upper and lower envelopes and Z^±(f) (A = 100 pA) | `zap_current`, `simulate` (`"ih"`), `envelope_impedance`, `impedance` | §4 |
| 9 | Low-pass × high-pass = band-pass cartoon | none (analytic schematic) | none, see recipe |
| 10 | (a) g^C_h and G^Der_h; (b) f_res; (c) Q, all vs. V0 | `ih_conductances`, `resonance_numeric` (`resonance_condition` gives the same f_res analytically) | §3 (panel a shows G^Der_h only) |
| 11 | A_h∞(V), τ_h(V), and the chord/derivative/slope conductances of I_h | `Ah_inf`, `tau_h`, `ih_conductances` | §1 |
| 12 | Impedance with an amplifying slope conductance G^S_NaP = 0, −1, −2 nS | `impedance(..., G_inst=...)`, `resonance_numeric(..., G_inst=...)` | §6 |

### Recipes

Run the setup block once, then any figure's block. Each block reproduces the curves of that
figure with the chapter's settings and prints the numbers quoted in its caption. All
together they run in under 5 s.

```python
# Setup
import numpy as np
import matplotlib.pyplot as plt
import resonance_model as m

P = m.PARAMS
```

**Fig. 2: step responses.** A −60 pA step from −70 mV (sag and rebound) and a +10 pA step
from −75 mV (amplification). Both steps run from 100 to 600 ms.

```python
# Fig. 2
dt = 0.05
t = np.arange(0, 900, dt)
on = (t >= 100) & (t < 600)

fig, ax = plt.subplots(1, 2, figsize=(10, 3))
for kind in ("passive", "ih"):                                  # (a)
    V, _ = m.simulate(np.where(on, -60.0, 0.0), dt, -70.0, kind)
    ax[0].plot(t, V, label=kind)
dV = {}
for kind in ("passive", "nap"):                                 # (b)
    V, _ = m.simulate(np.where(on, 10.0, 0.0), dt, -75.0, kind)
    ax[1].plot(t, V, label=kind)
    dV[kind] = V[t < 600][-1] + 75.0                            # steady deflection
for a in ax:
    a.set_xlabel("t (ms)"); a.set_ylabel("V (mV)"); a.legend()
print("amplification by I_NaP: x%.1f" % (dV["nap"] / dV["passive"]))   # x1.8
```

**Fig. 3: negative slope conductance.** The I–V curves are steady-state currents. The total
slope conductance is G^S = g_L + G^S_NaP, and its zero crossings bound the unstable window.

```python
# Fig. 3
V = np.linspace(-90, -35, 4000)
I_L = P["gL"] * (V - P["EL"])
I_NaP = P["gNaP"] * m.m_inf(V) * (V - P["ENa"])
GS = P["gL"] + m.inap_slope(V)               # total slope conductance (nS)

i = np.nonzero(np.diff(np.sign(GS)))[0]       # grid points just before each zero crossing
Vzero = V[i] - GS[i] * (V[i + 1] - V[i]) / (GS[i + 1] - GS[i])
Vstar = Vzero[0]
print("V* = %.1f mV; G^S < 0 between %.1f and %.1f mV" % (Vstar, *Vzero))   # -66.2, -59.5

fig, ax = plt.subplots(1, 2, figsize=(10, 3))
ax[0].plot(V, I_L, "--", label="$I_L$")
ax[0].plot(V, I_NaP, "-.", label="$I_{NaP}$")
ax[0].plot(V, I_L + I_NaP, label="$I_L + I_{NaP}$")
ax[0].set_ylabel("I (pA)"); ax[0].legend()
ax[1].plot(V, GS); ax[1].axhline(0, color="k", lw=0.5)
ax[1].fill_between(V, GS, 0, where=GS < 0, alpha=0.2)
ax[1].set_ylabel("$G^S$ (nS)")
for a in ax:
    a.set_xlabel("V (mV)")
```

**Fig. 4: non-decaying EPSPs.** An alpha-function EPSC (6 pA peak, τ_s = 3 ms) at −80 mV, at
V*, and 4 mV above V* (inside the window). Run the Fig. 3 block first, since it defines `Vstar`.

```python
# Fig. 4
dt = 0.02
t = np.arange(0, 400, dt)
Isyn = m.alpha_epsc(t, 6.0, 3.0)
for Vh in (-80.0, Vstar, Vstar + 4.0):
    V, _ = m.simulate(Isyn, dt, Vh, "nap", clamp_above=Vh + 25.0)
    plt.plot(t, V - Vh, label="$V_0$ = %.1f mV" % Vh)
plt.xlabel("t (ms)"); plt.ylabel(r"$\Delta V$ (mV)"); plt.legend()
```

`clamp_above` only caps the runaway trace inside the window, so the plot stays readable.

**Fig. 5: integration vs. coincidence detection.** Two passive compartments with
C = 100 pF and τ_m = C/g_L = 8 or 40 ms each receive five EPSCs (25 pA peak, τ_s = 2 ms),
either all at 50 ms or one every 25 ms from 50 to 150 ms.

```python
# Fig. 5
dt = 0.05
t = np.arange(0, 300, dt)
inputs = {"synchronous": [50.0] * 5, "spread": [50.0, 75.0, 100.0, 125.0, 150.0]}

fig, ax = plt.subplots(1, 2, figsize=(10, 3), sharey=True)
for j, (name, times) in enumerate(inputs.items()):
    I = sum(m.alpha_epsc(t - t0, 25.0, 2.0) for t0 in times)
    for tau_m in (40.0, 8.0):
        p = dict(P, gL=P["C"] / tau_m)
        V, _ = m.simulate(I, dt, P["EL"], "passive", p=p)
        ax[j].plot(t, V - P["EL"], label=r"$\tau_m$ = %g ms" % tau_m)
    ax[j].set_title(name); ax[j].set_xlabel("t (ms)")
ax[0].set_ylabel(r"$\Delta V$ (mV)"); ax[0].legend()
```

**Fig. 6: parallel RLC circuit.** These are analytic curves from Eq. (1.18) in normalized
units (R = L = C = 1, so f_res = 1/(2π) and ω/ω_res = f/f_res).

```python
# Fig. 6
x = np.linspace(0.05, 4.0, 800)          # f / f_res
B = x - 1 / x                            # susceptance B = wC - 1/(wL), times R
Z = 1 / np.sqrt(1 + B**2)                # |Z| / R
fig, ax = plt.subplots(2, 1, figsize=(5, 4), sharex=True)
ax[0].plot(x, Z); ax[0].set_ylabel("|Z|/R")
ax[1].plot(x, B); ax[1].axhline(0, color="k", lw=0.5); ax[1].set_ylabel("B(f)")
ax[1].set_xlabel("$f/f_{res}$"); ax[1].set_ylim(-3, 3)
```

**Fig. 7: the ZAP protocol.** A = 50 pA, 0.5 → 20 Hz over T = 20 s, V0 = −70 mV. The
dashed line in the chapter marks the time at which F(t) = f_res.

```python
# Fig. 7
T, dt, f_low, f_high = 20000.0, 0.02, 0.5, 20.0
t = np.arange(0, T, dt)
I, F, phase = m.zap_current(t, 50.0, f_low, f_high, T)
V_passive, _ = m.simulate(I, dt, -70.0, "passive")
V_ih, _ = m.simulate(I, dt, -70.0, "ih")

f_res = m.resonance_condition(-70.0)[1]
t_res = T / 1000 * np.log(f_res / f_low) / np.log(f_high / f_low)   # s
print("f_res = %.2f Hz, reached at t = %.1f s" % (f_res, t_res))    # 4.93 Hz, 12.4 s

fig, ax = plt.subplots(3, 1, figsize=(8, 5), sharex=True)
ax[0].plot(t / 1000, I, lw=0.3); ax[0].set_ylabel("I (pA)")
ax[1].plot(t / 1000, V_passive, lw=0.3); ax[1].set_ylabel("V (mV)")
ax[2].plot(t / 1000, V_ih, lw=0.3); ax[2].set_ylabel("V (mV)")
ax[2].axvline(t_res, ls="--", color="k"); ax[2].set_xlabel("t (s)")
```

**Fig. 8: impedance asymmetry.** The same protocol with A = 100 pA and I_h only.
`envelope_impedance` returns Z^+ and Z^- cycle by cycle (Eq. 1.24). Because the sweep is
exponential, each cycle's frequency maps back to a time, which gives the envelopes of panel (a).
Run the Fig. 7 block first, since it defines `T`, `t`, `f_low`, `f_high` and `t_res`.

```python
# Fig. 8
A, V0 = 100.0, -70.0
I, F, phase = m.zap_current(t, A, f_low, f_high, T)
V, _ = m.simulate(I, dt, V0, "ih")
f_k, Zp, Zm, Zconv = m.envelope_impedance(V, phase, F, A, V0)   # Hz, MOhm

t_k = T / 1000 * np.log(f_k / f_low) / np.log(f_high / f_low)  # s
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
ax[0].plot(t / 1000, V, lw=0.3, color="0.7")
ax[0].plot(t_k, V0 + A * Zp / 1000, label="upper ($Z^+$)")      # MOhm x pA / 1000 = mV
ax[0].plot(t_k, V0 - A * Zm / 1000, label="lower ($Z^-$)")
ax[0].axvline(t_res, ls="--", color="k")
ax[0].set_xlabel("t (s)"); ax[0].set_ylabel("V (mV)"); ax[0].legend()
ax[1].plot(f_k, Zp, label="$Z^+$"); ax[1].plot(f_k, Zm, label="$Z^-$")
ax[1].plot(f_k, np.abs(m.impedance(f_k, V0)), "k--", label="linear |Z|")
ax[1].set_xlabel("f (Hz)"); ax[1].set_ylabel(r"M$\Omega$"); ax[1].legend()
```

Try A = 5 pA: Z^+ and Z^- then merge onto the linear |Z|.

**Fig. 9: two-filter cartoon.** These are schematic first-order filters with corner
frequencies of 4 and 5 Hz. They don't come from the membrane model.

```python
# Fig. 9
f = np.logspace(np.log10(0.2), np.log10(60), 600)
low = 1 / np.sqrt(1 + (f / 4.0) ** 2)
high = (f / 5.0) / np.sqrt(1 + (f / 5.0) ** 2)
band = low * high / (low * high).max()
for y, lab in ((low, "low-pass"), (high, "high-pass"), (band, "band-pass")):
    plt.semilogx(f, y, label=lab)
plt.xlabel("f (Hz)"); plt.ylabel("normalized gain"); plt.legend()
```

**Fig. 10: voltage dependence.** The conductances are evaluated at each holding potential
V0, and f_res and Q come from the linearized impedance.

```python
# Fig. 10
V0s = np.linspace(-95, -55, 161)
gC, GDer, _, tau = m.ih_conductances(V0s)
res = np.array([m.resonance_numeric(v) for v in V0s])   # columns: f_res, |Z|max, |Z(0)|, Q
f_res, Q = res[:, 0], res[:, 3]
print("G^Der_h peaks at %.1f mV, Q at %.1f mV, f_res (%.1f Hz) at %.1f mV; no peak above %.1f mV"
      % (V0s[GDer.argmax()], V0s[Q.argmax()], f_res.max(), V0s[f_res.argmax()],
         V0s[f_res > 0][-1]))          # -82.0, -80.8, 6.2 Hz at -86.5, -59.2

fig, ax = plt.subplots(1, 3, figsize=(12, 3))
ax[0].plot(V0s, GDer, label="$G^{Der}_h$"); ax[0].plot(V0s, gC, "--", label="$g^C_h$")
ax[0].set_ylabel("nS"); ax[0].legend()
ax[1].plot(V0s, f_res); ax[1].set_ylabel("$f_{res}$ (Hz)")
ax[2].plot(V0s, Q); ax[2].set_ylabel("Q")
for a in ax:
    a.set_xlabel("$V_0$ (mV)"); a.axvline(-82.0, ls="--", color="0.6")
```

**Fig. 11: I_h gating and conductances.**

```python
# Fig. 11
V = np.linspace(-110, -40, 701)
gC, GDer, GS, _ = m.ih_conductances(V)
fig, ax = plt.subplots(1, 3, figsize=(12, 3))
ax[0].plot(V, m.Ah_inf(V)); ax[0].set_ylabel(r"$A_h^\infty$")
ax[1].plot(V, m.tau_h(V)); ax[1].set_ylabel(r"$\tau_h$ (ms)")
ax[2].plot(V, gC, "--", label="chord"); ax[2].plot(V, GDer, "-.", label="derivative")
ax[2].plot(V, GS, label="slope"); ax[2].set_ylabel("nS"); ax[2].legend()
for a in ax:
    a.set_xlabel("V (mV)"); a.axvline(-80.0, ls="--", color="0.6")
```

**Fig. 12: an amplifying current enlarges resonance.** I_NaP activates fast enough to enter
as an instantaneous slope conductance, `G_inst` = G^S_NaP, in Eq. (1.33).

```python
# Fig. 12
f = np.linspace(0.1, 25, 800)
for G in (0.0, -1.0, -2.0):
    plt.plot(f, np.abs(m.impedance(f, -70.0, G_inst=G)), label="$G^S_{NaP}$ = %g nS" % G)
    fr, Zmax, Z0, Q = m.resonance_numeric(-70.0, G_inst=G)
    print("G^S_NaP = %+.0f nS: f_res = %.2f Hz, |Z(0)| = %.0f, |Z|max = %.0f MOhm, Q = %.2f"
          % (G, fr, Z0, Zmax, Q))
plt.xlabel("f (Hz)"); plt.ylabel(r"|Z| (M$\Omega$)"); plt.legend()
```

The printed values are f_res 4.93 → 4.50 Hz, |Z(0)| 121 → 160 MΩ, peak 151 → 212 MΩ and
Q 1.25 → 1.33. Add `with_ih=False` to `impedance` to check that I_NaP alone produces no peak.

---

## Function reference

| Function | Returns | Chapter | Used in Figs. |
|---|---|---|---|
| `PARAMS` | Default parameters (dictionary) | Table 1.2 | all |
| `boltzmann(V, V_half, k)`, `dboltzmann(V, V_half, k)` | A∞(V) and dA∞/dV | Eq. 1.4 | via the functions below |
| `Ah_inf(V)`, `dAh_inf(V)` | I_h activation and its slope | Eq. 1.4 | 11 |
| `tau_h(V)` | I_h activation time constant (ms) | Table 1.2 | 10, 11 (and all I_h simulations) |
| `ih_conductances(V0)` | (g^C_h, G^Der_h, G^S_h, τ_h) at V0 | Eq. 1.32 | 10, 11 |
| `m_inf(V)`, `dm_inf(V)` | I_NaP activation and its slope | Eq. 1.4 | 3 |
| `inap_slope(V)` | G^S_NaP (negative where the derivative term dominates) | Eqs. 1.9, 1.13 | 3, 4 |
| `impedance(f, V0, G_inst=0, with_ih=True)` | Complex Z(f) in MΩ of the linearized membrane | Eqs. 1.26, 1.27, 1.33 | 8, 12 |
| `resonance_numeric(V0, G_inst=0)` | (f_res, \|Z\|max, \|Z(0)\|, Q), found by brute force; f_res = 0 when there is no peak | — | 10, 12 |
| `resonance_condition(V0, G_inst=0)` | (has_resonance, f_res, κ, γ), analytic | Eqs. 1.28–1.29 | 7 (dashed line) |
| `zap_current(t, A, f_low, f_high, T)` | (I, F(t), phase) of the exponential chirp | Eqs. 1.22–1.23 | 7, 8 |
| `alpha_epsc(t, amp, tau_s)` | Alpha-function synaptic current (pA) | — | 4, 5 |
| `holding_current(V0, kind)` | Constant current that makes V0 a steady state | — | all simulations |
| `simulate(Iapp, dt, V0, kind, clamp_above=None)` | (V, A_h) from forward-Euler integration; `kind` is `"passive"`, `"ih"`, `"nap"` or `"ih+nap"` | Eqs. 1.2–1.3 | 2, 4, 5, 7, 8 |
| `envelope_impedance(V, phase, F, A, V_hold)` | (f_k, Z^+, Z^-, conventional \|Z\|) per stimulus cycle | Eq. 1.24 | 8 |


