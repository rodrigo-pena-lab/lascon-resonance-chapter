# Code for "Modeling Frequency-Dependent Neuronal Interactions"

Companion code for the chapter by L. Knowles, C. C. Ceballos, A. Shepard and R. Pena.


## Contents

| File | What it does |
|---|---|
| `resonance_model.py` | The models (leak + I_h, leak + I_NaP), the linearized impedance (Eq. 1.26), the resonance condition and closed-form f_res (Eqs. 1.28–1.29), the ZAP stimulus with the correct phase (Eqs. 1.22–1.23), simulations, and the Z+/Z- envelope analysis (Eq. 1.24). |
| `explore_resonance.ipynb` | Student notebook: conductances, impedance, f_res(V0) and Q(V0), ZAP and Z±, negative slope conductance and non-decaying EPSPs, amplification of resonance. Cells marked **Try this** invite parameter changes. |


## Requirements

Python ≥ 3.9 with `numpy`; `matplotlib` and Jupyter for the notebook.

```bash
pip install numpy matplotlib jupyter
python make_figure_data.py          # regenerate figdata/
jupyter notebook explore_resonance.ipynb
```

