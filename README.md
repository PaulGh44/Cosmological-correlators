# Cosmological correlators from Euclidean wormholes

Python code accompanying the paper *Cosmological correlators from Euclidean wormholes* by Panos Betzios, Paul Ghiringhelli, Ioannis D. Gialamas and Olga Papadoulaki.

This repository computes the mode functions and power spectrum of a free, massless probe scalar field on closed FLRW backgrounds prepared by the no-boundary and Euclidean half-wineglass wormhole proposals. It combines numerical integration of the Riccati equation along the complex time contour with exact de Sitter results and large-harmonic-number WKB estimates.

## Installation

Python 3.10 or later is required. The dependencies are NumPy, SciPy and Matplotlib. Download the repository (GitHub **Code → Download ZIP**) or clone it using the URL shown under **Code**, then open a terminal in the repository directory.

Create a virtual environment (recommended):

```bash
python -m venv .venv
```

Activate it on Linux/macOS:

```bash
source .venv/bin/activate
```

On Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The supplied code has been tested with Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8. These exact versions can be installed on Python 3.13 with `python -m pip install -r requirements-tested.txt`.

## Reproducing the figures

Display all four figures:

```bash
python main.py
```

Display one or more selected figures:

```bash
python main.py --figures 8
python main.py --figures 5 7
python main.py --figures 11
```

The figures open in Matplotlib windows. No datasets or figure files are automatically written to disk. Use the save button in the Matplotlib window to export a plot, for example as a PDF or PNG. A graphical backend is required for interactive display.

The figure numbers and equation references below follow the manuscript version used by the supplied code.

| Figure | Description | Parameters |
| :--- | :--- | :--- |
| 5 | Exact no-boundary mode functions, Eq. (3.39) | H = 1; n = 2, 3, 5, 15 |
| 7 | Numerical and leading-order WKB wineglass mode functions, Appendix D | H = 1; H_II = 0.85; rho_rad = 3/16; n = 2, 3, 5, 15 |
| 8 | Late-time dimensionless wineglass spectrum normalized to the Bunch–Davies value, Eq. (3.64), with a zoomed inset | H = 1; H_II = 0.85; rho_rad = 3/16; n = 2, …, 20 |
| 11 | Discrepancy with the Euclidean vacuum at nucleation, Eq. (A.3) | Fixed H_I from the baseline H_II = 10, rho_rad = 3/16; radiation densities 3/16, 0.2, 1; n = 2, …, 15 |

For Figure 8, the blue dots are numerical results at integer harmonics. The red curve is the analytic estimate evaluated directly on a dense grid, with red markers at the integer harmonics. Its continuous extension is for visualization only. The shaded region is a heuristic truncation estimate, ±0.14578125/n^5, for the plotted parameters; it is not a rigorous error bound or a statistical confidence interval. In particular, the asymptotic expansion need not be controlled for the lowest harmonics.

Figure 11 deliberately uses the formal extrapolation of the piecewise background discussed in Appendix A. These parameters need not satisfy the physical upper bound in Eq. (2.23). The comparison uses a Bunch–Davies background with the same nucleation radius as each wineglass model.

## Code structure

| File | Purpose |
| :--- | :--- |
| `main.py` | Figure generation, parameter choices and command-line interface. |
| `Model.py` | Background scale factors, contour segments, Euclidean initial conditions and analytic mode functions / spectra. |
| `Solveur.py` | Numerical Riccati integration along the complex contour and reconstruction of the normalized mode functions. |
| `Power_spectrum.py` | Extraction of the power spectrum and its dimensionless form. |
| `tests/test_reproduction.py` | Headless figure-rendering smoke test and exact no-boundary benchmark. |

## Numerical conventions and settings

The Euclidean branch uses the Wick rotation t = −iτ. The Riccati variable is W_n = −i a³ (∂_t χ_n)/χ_n. For n ≥ 2 the power spectrum is P(n; t) = 1/[2 Re W_n(t)], and the dimensionless spectrum is n(n² − 1) P(n; t)/(2π²). The homogeneous mode n = 1 is treated separately in the paper and is excluded by `PowerSpectrum.extract`.

The default settings are defined at the top of `main.py`: cutoff `DELTA = 1e-4`, `N_EVAL = 1000`, relative tolerance `RTOL = 1e-10` and absolute tolerance `ATOL = 1e-12`. The integrator is SciPy's `DOP853`. The late-time numerical evaluation for the wineglass spectrum uses t_final = 20/H, and the mode reconstruction approximates the normalization χ_n(∞) = 1 by χ_n(t_final) = 1. The nucleation comparison terminates the integration at t = 0.

The wineglass model takes `H_II` and `rho_rad` as input and derives the remaining background parameters. To explore another model, adjust the corresponding parameters in `main.py`. The Figure 8 uncertainty coefficient is specific to its default parameters and should be reconsidered when varying them. The piecewise WKB switches in Figure 7 are heuristic plotting prescriptions, not general overlap criteria.

## Tests

Run the tests without opening graphical windows:

```bash
python -m unittest discover -s tests -v
```

The tests render all four figures with the non-interactive Agg backend and check the numerical no-boundary spectrum against its exact finite-time result. The GitHub Actions workflow runs these tests on pushes and pull requests.

## Citation

If you use this code in academic work, please cite the companion paper:

Panos Betzios, Paul Ghiringhelli, Ioannis D. Gialamas and Olga Papadoulaki, *Cosmological correlators from Euclidean wormholes*.

See `CITATION.cff` for machine-readable citation metadata.
