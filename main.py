"""Reproduce Figures 5, 7, 8 and 11 of the companion paper.

Requirements: Python >= 3.10, NumPy, SciPy >= 1.12 and Matplotlib.
Run ``python main.py`` for all figures, or e.g. ``python main.py --figures 7 8``.
All calculations are performed in memory; no datasets or figures are saved.
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from Model import NoBoundaryModel, WineglassModel
from Power_spectrum import PowerSpectrum
from Solveur import Solveur


# Numerical settings (Appendix E).
DELTA = 1e-4
N_EVAL = 1000
RTOL = 1e-10
ATOL = 1e-12
MODE_NUMBERS = (2, 3, 5, 15)
FIGURE_NUMBERS = (5, 7, 8, 11)
RHO_RAD = 3.0 / 16.0
REAL_COLOR = "#159ab5"
IMAG_COLOR = "#cf1764"
NUM_COLOR = "#0056a6"
ANA_COLOR = "#d62728"
SPECTRUM_LABEL = r"$(\Delta_n^\Phi)^2/(H^2/4\pi^2)$"


def make_solver(model, mode_numbers=()):
    """Use the same integration settings for every numerical figure."""
    return Solveur(model, N_eval=N_EVAL, rtol=RTOL, atol=ATOL,
                   method="DOP853", mode_function_n_values=list(mode_numbers))


def solve_modes(model, n_values, mode_numbers=()):
    """Integrate to late time and retain reconstructed modes only as needed."""
    solver = make_solver(model, mode_numbers)
    return {n: solver.solve_W(n, DELTA, 20.0 / model.H) for n in n_values}


def normalized_spectrum(model, solutions, n_values):
    """Dimensionless spectrum divided by its late-time BD value (3.38)."""
    bd = model.H**2 / (4.0 * np.pi**2)
    return np.array([PowerSpectrum.extract(solutions[n]).dimensionless_power / bd
                     for n in n_values])


def style_axis(ax):
    ax.tick_params(direction="in", top=True, right=True)
    ax.minorticks_on()
    ax.tick_params(which="minor", direction="in", top=True, right=True)


def mode_panel(ax, n, limits):
    ax.set(xlim=limits, xlabel=r"$s$")
    ax.axhline(0, color="0.75", lw=0.8, ls="--", zorder=0)
    ax.text(0.97, 0.97, rf"$n={n}$", transform=ax.transAxes, ha="right",
            va="top", bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.3"))
    style_axis(ax)


def plot_components(ax, s, chi, linestyle="-", suffix=""):
    ax.plot(s, chi.real, color=REAL_COLOR, ls=linestyle, lw=1.4,
            label=r"$\Re(\chi_n)$" + suffix)
    ax.plot(s, chi.imag, color=IMAG_COLOR, ls=linestyle, lw=1.4,
            label=r"$\Im(\chi_n)$" + suffix)


def figure_5():
    """Exact no-boundary mode functions, Eq. (3.39), with H=1."""
    model = NoBoundaryModel(H=1.0)
    tau = np.linspace(model.tau_SP, 0, N_EVAL)
    t = np.linspace(0, 6, N_EVAL)
    s = np.concatenate((tau, t[1:]))
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.8), layout="constrained",
                             num="Figure 5 — No-boundary modes")
    for ax, n in zip(axes.flat, MODE_NUMBERS):
        chi = np.concatenate((model.Analytic_mode_function_Euclidean(n, tau),
                              model.Analytic_mode_function_Lorentzian(n, t[1:])))
        # Figure 5 uses a solid real part and a dashed imaginary part.
        ax.plot(s, chi.real, color=REAL_COLOR, lw=1.4, label=r"$\Re(\chi_n)$")
        ax.plot(s, chi.imag, color=IMAG_COLOR, lw=1.4, ls="--", label=r"$\Im(\chi_n)$")
        ax.axvline(0, color="0.65", ls="--", lw=0.8)
        mode_panel(ax, n, (model.tau_SP, 6))
    axes[0, 0].legend(frameon=False, loc="lower right", fontsize=9)
    return fig


def figure_7(model, solutions):
    """Numerical and piecewise leading-order WKB wineglass modes (Appendix D)."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.8), layout="constrained",
                             num="Figure 7 — Wineglass modes")
    for ax, n in zip(axes.flat, MODE_NUMBERS):
        solution = solutions[n]
        tau_I, tau_II = [-segment.t.imag for segment in solution.segments[:2]]
        t = solution.segments[2].t.real
        tau = np.concatenate((tau_I, tau_II[1:]))
        s = np.concatenate((tau, t[1:]))
        chi_I, chi_II, chi_L = solution.chi_numerical
        numerical = np.concatenate((chi_I, chi_II[1:], chi_L[1:]))
        analytic = np.concatenate((model.Analytic_mode_function_Euclidean(n, tau),
                                   model.Analytic_mode_function_Lorentzian(n, t[1:])))
        plot_components(ax, s, numerical, suffix=" numerical")
        plot_components(ax, s, analytic, "--", suffix=" analytic")
        for switch in (model.tau_WKB_start, 0, model.t_WKB_end):
            ax.axvline(switch, color="0.55", ls="--", lw=0.8)
        mode_panel(ax, n, (-5, 5))
    axes[0, 0].legend(frameon=False, loc="lower right", fontsize=8)
    return fig


def figure_8(model, solutions):
    """Late-time normalized spectrum and Eq. (3.64), including a zoom inset."""
    n = np.arange(2, 21)
    numerical = normalized_spectrum(model, solutions, n)
    # Smooth extension of Eq. (3.64), not an interpolation of discrete modes.
    # Only integer n are physical harmonics on S^3.
    fine_n = np.linspace(n[0], n[-1], 100 * (len(n) - 1) + 1)
    analytic = model.analytic_spectrum_ratio(fine_n)
    fig, ax = plt.subplots(figsize=(7, 4.7), layout="constrained",
                           num="Figure 8 — Wineglass spectrum")
    inset = ax.inset_axes([0.48, 0.11, 0.49, 0.48])
    for panel in (ax, inset):
        panel.plot(n, numerical, linestyle="none", marker="o", color=NUM_COLOR,
                   ms=5, label="Numerical", zorder=3)
        panel.plot(
            fine_n, analytic,
            color="#EB9999",
            lw=1.2,
            marker="o",
            markerfacecolor="#CC0000",
            markeredgecolor="#CC0000",
            markeredgewidth=0,
            markevery=100,
            ms=3.5,
            label="Analytic",
            zorder=4,
        )
        analytic_error = 0.14578125 / fine_n**5
        panel.fill_between(
            fine_n,
            analytic - analytic_error,
            analytic + analytic_error,
            color=ANA_COLOR,
            alpha=0.15,
            linewidth=0,
            label="Estimated truncation error",
        )
        panel.axhline(1, color="0.55", ls="--", lw=1)
        panel.ticklabel_format(axis="y", style="plain", useOffset=False)
        style_axis(panel)
    ax.set(xlim=(1.5, 20.5), xlabel=r"$n$", ylabel=SPECTRUM_LABEL)
    ax.set_xticks(np.arange(2, 21, 2))
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.93))
    inset.set(xlim=(3.9, 20.3), ylim=(0.99969, 1.00002), xticks=[4, 8, 12, 16, 20])
    inset.tick_params(labelsize=8)
    ax.indicate_inset_zoom(inset, edgecolor="0.4", alpha=0.6)
    return fig


def figure_11(baseline):
    """Eq. (A.3) for three radiation densities, keeping H_I fixed.

    Match the BD radius separately for each wineglass model: a_0^2 = 4 rho_rad.
    The baseline H_II=10 and the other extrapolated backgrounds are intentional.
    """
    n = np.arange(2, 16)
    H_I = baseline.H_I
    fig, ax = plt.subplots(figsize=(6.7, 4.4), layout="constrained",
                           num="Figure 11 — Nucleation discrepancy")
    for rho, color in zip((RHO_RAD, 0.2, 1.0), (NUM_COLOR, ANA_COLOR, "#569da0")):
        if rho == baseline.rho_rad:
            model = baseline
        else:
            # Invert Eq. (2.22) at fixed H_I.
            denominator = 16 * rho * H_I**2 - (np.sqrt(5) - 2)
            if denominator <= 0:
                raise ValueError("Radiation density is incompatible with fixed H_I.")
            model = WineglassModel(np.sqrt(2 * H_I**2 / denominator), rho)
        solver = make_solver(model)
        W0 = np.array([solver.solve_W(int(j), DELTA, 0.0).W_final for j in n])
        a0_squared = model.scale_factor_lorentzian(0.0)**2
        W_BD = a0_squared * (n**2 - 1) / n
        discrepancy = ((W0 - W_BD) / W0).real
        ax.plot(n, discrepancy, "o-", ms=4, lw=1.2, color=color,
                label=rf"$\tilde{{\rho}}_{{\rm rad}}^L={rho:g}$")
    fine_n = np.linspace(2, 15, 300)
    ax.plot(fine_n, 1 / (4 * fine_n**2), "--", color="0.5", label=r"$1/(4n^2)$")
    ax.set(xlim=(1.4, 15.6), xlabel=r"$n$",
           ylabel=r"$\left.\Delta\mathcal{W}_n/\mathcal{W}_n\right|_{t=0}$")
    ax.set_xticks(np.arange(2, 16, 2))
    ax.legend(frameon=False, title=rf"$H_{{\rm I}}={H_I:.4f}$")
    style_axis(ax)
    return fig


def main(figures=FIGURE_NUMBERS):
    """Create the selected plots, reusing numerical integrations."""
    if 5 in figures:
        figure_5()
    if 7 in figures or 8 in figures:
        model = WineglassModel(H_II=0.85, rho_rad=RHO_RAD)
        n_values = range(2, 21) if 8 in figures else MODE_NUMBERS
        solutions = solve_modes(model, n_values, MODE_NUMBERS if 7 in figures else ())
        if 7 in figures:
            figure_7(model, solutions)
        if 8 in figures:
            figure_8(model, solutions)
    if 11 in figures:
        # Appendix A formally extends the background beyond Eq. (2.23).
        model = WineglassModel(H_II=10.0, rho_rad=RHO_RAD)
        figure_11(model)
    plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", nargs="+", type=int, choices=FIGURE_NUMBERS,
                        default=FIGURE_NUMBERS, help="figure numbers (default: all four)")
    main(parser.parse_args().figures)
