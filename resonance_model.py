"""
resonance_model.py
==================

"""
import numpy as np

# ----------------------------------------------------------------------------
# Parameters (Table "Parameters of the worked example" in the chapter)
# ----------------------------------------------------------------------------
PARAMS = dict(
    C=100.0,      # membrane capacitance (pF)
    gL=5.0,       # leak conductance (nS)
    EL=-70.0,     # leak reversal potential (mV)
    # I_h -- hyperpolarization-activated, non-inactivating, restorative
    gh=3.0,       # maximal conductance (nS)
    Eh=-30.0,     # reversal potential (mV)
    Vh_half=-80.0,  # half-activation (mV)
    kh=-7.0,      # slope (mV); negative -> activates with hyperpolarization
    tau0=15.0,    # tau_h(V) = tau0 + tau1 * sech((V - Vh_half)/tau_w)   (ms)
    tau1=50.0,
    tau_w=12.0,
    # I_NaP -- persistent sodium, amplifying; activation treated as instantaneous
    gNaP=1.0,     # maximal conductance (nS)
    ENa=60.0,     # sodium reversal potential (mV)
    Vm_half=-62.0,  # half-activation (mV)
    km=5.0,       # slope (mV)
)

P = PARAMS  # short alias


def boltzmann(V, V_half, k):
    """Steady-state gating function, Eq. (A_k^inf) of the chapter."""
    return 1.0 / (1.0 + np.exp((V_half - V) / k))


def dboltzmann(V, V_half, k):
    """Derivative dA^inf/dV of the Boltzmann function."""
    a = boltzmann(V, V_half, k)
    return a * (1.0 - a) / k


# --- I_h -------------------------------------------------------------------
def Ah_inf(V, p=P):
    return boltzmann(V, p["Vh_half"], p["kh"])


def dAh_inf(V, p=P):
    return dboltzmann(V, p["Vh_half"], p["kh"])


def tau_h(V, p=P):
    return p["tau0"] + p["tau1"] / np.cosh((V - p["Vh_half"]) / p["tau_w"])


def ih_conductances(V0, p=P):
    """Chord, derivative and slope conductance of I_h at V0 (nS) and tau_h(V0) (ms)."""
    gC = p["gh"] * Ah_inf(V0, p)
    GDer = p["gh"] * (V0 - p["Eh"]) * dAh_inf(V0, p)
    return gC, GDer, gC + GDer, tau_h(V0, p)


# --- I_NaP -----------------------------------------------------------------
def m_inf(V, p=P):
    return boltzmann(V, p["Vm_half"], p["km"])


def dm_inf(V, p=P):
    return dboltzmann(V, p["Vm_half"], p["km"])


def inap_slope(V, p=P):
    """Slope conductance of I_NaP (nS); negative where the derivative term dominates."""
    return p["gNaP"] * (m_inf(V, p) + (V - p["ENa"]) * dm_inf(V, p))


# ----------------------------------------------------------------------------
# Linearized impedance (box "Deriving the input impedance")
# ----------------------------------------------------------------------------
def impedance(f, V0, G_inst=0.0, p=P, with_ih=True):
    """
    Complex impedance Z(f) in MOhm of the leak + I_h membrane linearized at V0.

        Z(f) = 1 / [ g + i w C + G^Der_h / (1 + i w tau_h) ],
        g    = g_L + g^C_h + G_inst,

    where G_inst is the slope conductance of any additional current whose gating
    is fast enough to be treated as instantaneous (e.g. G^S_NaP < 0).
    """
    w = 2 * np.pi * np.asarray(f, dtype=float) / 1000.0     # rad/ms
    gC, GDer, _, tau = ih_conductances(V0, p)
    if not with_ih:
        gC, GDer = 0.0, 0.0
    g = p["gL"] + gC + G_inst
    Y = g + 1j * w * p["C"] + GDer / (1 + 1j * w * tau)     # admittance (nS)
    return 1000.0 / Y


def resonance_numeric(V0, G_inst=0.0, p=P, fmax=40.0, n=40000):
    """f_res (Hz, 0 if no peak), |Z|max, |Z(0)| and Q = |Z|max/|Z(0)| by brute force."""
    f = np.linspace(0.0, fmax, n)
    Z = np.abs(impedance(f, V0, G_inst, p))
    i = int(np.argmax(Z))
    return (f[i] if i > 0 else 0.0), Z[i], Z[0], Z[i] / Z[0]


def resonance_condition(V0, G_inst=0.0, p=P):
    """
    Analytic resonance test for one delayed restorative current
    (Brunel, Hakim & Richardson 2003, Phys. Rev. E 67:051916), in chapter notation:

        alpha = tau_h g / C,   beta = tau_h G^Der_h / C,   g = g_L + g^C_h + G_inst
        resonance  <=>  beta^2 + 2 beta (1 + alpha) > 1
        f_res = (1 / (2 pi tau_h)) * sqrt( sqrt(beta^2 + 2 beta (1 + alpha)) - 1 )

    Returns (has_resonance, f_res in Hz, alpha, beta).
    """
    gC, GDer, _, tau = ih_conductances(V0, p)
    g = p["gL"] + gC + G_inst
    alpha = tau * g / p["C"]
    beta = tau * GDer / p["C"]
    s = beta ** 2 + 2 * beta * (1 + alpha)
    if s <= 1:
        return False, 0.0, alpha, beta
    w = np.sqrt(np.sqrt(s) - 1) / tau       # rad/ms
    return True, 1000.0 * w / (2 * np.pi), alpha, beta


# ----------------------------------------------------------------------------
# Stimuli
# ----------------------------------------------------------------------------
def zap_current(t, A, f_low, f_high, T):
    """
    Exponential chirp with instantaneous frequency F(t) = f_low (f_high/f_low)^(t/T).
    The phase is 2*pi * integral_0^t F(s) ds  (NOT 2*pi*F(t)*t, whose instantaneous
    frequency would be F(t) + t F'(t)).  t and T in ms, frequencies in Hz.
    Returns (I in pA, F in Hz).
    """
    r = f_high / f_low
    Ts = T / 1000.0
    ts = np.asarray(t) / 1000.0
    F = f_low * r ** (ts / Ts)
    phase = 2 * np.pi * f_low * Ts / np.log(r) * (r ** (ts / Ts) - 1.0)
    return A * np.sin(phase), F, phase


def alpha_epsc(t, amp, tau_s):
    """Alpha-function synaptic current (pA), peak amp at t = tau_s; zero for t < 0."""
    t = np.asarray(t)
    return np.where(t >= 0, amp * (t / tau_s) * np.exp(1 - t / tau_s), 0.0)


# ----------------------------------------------------------------------------
# Simulations (forward Euler; dt = 0.02-0.05 ms is ample for these time scales)
# ----------------------------------------------------------------------------
def holding_current(V0, kind, p=P):
    """Constant bias current (pA) that makes V0 a steady state."""
    I = p["gL"] * (V0 - p["EL"])
    if kind in ("ih", "ih+nap"):
        I += p["gh"] * Ah_inf(V0, p) * (V0 - p["Eh"])
    if kind in ("nap", "ih+nap"):
        I += p["gNaP"] * m_inf(V0, p) * (V0 - p["ENa"])
    return I


def simulate(Iapp, dt, V0, kind="ih", p=P, clamp_above=None):
    """
    Integrate  C dV/dt = -I_L - I_h - I_NaP + I_hold + Iapp(t),
               dA_h/dt = (A_h^inf(V) - A_h)/tau_h(V)
    starting from the steady state at V0.  kind in {"passive","ih","nap","ih+nap"}.
    Returns V (mV) and A_h on the same grid as Iapp.
    """
    Ib = holding_current(V0, kind, p)
    n = len(Iapp)
    V = np.empty(n); Ah = np.empty(n)
    v, a = V0, Ah_inf(V0, p)
    C, gL, EL = p["C"], p["gL"], p["EL"]
    use_h = kind in ("ih", "ih+nap")
    use_nap = kind in ("nap", "ih+nap")
    for i in range(n):
        V[i] = v; Ah[i] = a
        I_ion = gL * (v - EL)
        if use_h:
            I_ion += p["gh"] * a * (v - p["Eh"])
        if use_nap:
            I_ion += p["gNaP"] * m_inf(v, p) * (v - p["ENa"])
        v_new = v + dt * (-I_ion + Ib + Iapp[i]) / C
        if use_h:
            a += dt * (Ah_inf(v, p) - a) / tau_h(v, p)
        v = v_new
        if clamp_above is not None:
            v = min(v, clamp_above)
    return V, Ah


# ----------------------------------------------------------------------------
# Z+ / Z- from a ZAP response (Pena et al. 2019, Chaos 29:103135)
# ----------------------------------------------------------------------------
def envelope_impedance(V, phase, F, A, V_hold, skip_cycles=1):
    """
    Split the response into stimulus cycles (one cycle = 2*pi of ZAP phase).
    In each cycle k take the largest depolarization and hyperpolarization
    relative to V_hold and assign them to the cycle's mean input frequency:

        Z+(f_k) = (max V - V_hold) / A,     Z-(f_k) = (V_hold - min V) / A,
        |Z|(f_k) = (max V - min V) / (2A) = (Z+ + Z-)/2.

    Returns f_k (Hz), Z+, Z-, Z (MOhm).
    """
    cyc = np.floor(phase / (2 * np.pi)).astype(int)
    f_k, zp, zm = [], [], []
    for k in range(skip_cycles, cyc.max()):
        idx = np.nonzero(cyc == k)[0]
        if idx.size < 4:
            continue
        seg = V[idx]
        f_k.append(F[idx].mean())
        zp.append((seg.max() - V_hold) / A * 1000.0)
        zm.append((V_hold - seg.min()) / A * 1000.0)
    f_k, zp, zm = map(np.array, (f_k, zp, zm))
    return f_k, zp, zm, 0.5 * (zp + zm)
