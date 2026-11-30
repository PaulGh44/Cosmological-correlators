"""Lightweight regression and rendering checks for the public code."""
import unittest
from unittest.mock import patch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import main
from Model import NoBoundaryModel
from Power_spectrum import PowerSpectrum


class ReproductionTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_all_figures_render(self):
        with patch.object(plt, "show"):
            main.main()
        figures = [plt.figure(number) for number in plt.get_fignums()]
        self.assertEqual(len(figures), len(main.FIGURE_NUMBERS))
        for fig, number in zip(figures, main.FIGURE_NUMBERS):
            with self.subTest(figure=number):
                self.assertTrue(fig.get_label().startswith(f"Figure {number} "))
                fig.canvas.draw()

    def test_exact_no_boundary_spectrum(self):
        model = NoBoundaryModel(H=1.0)
        solver = main.make_solver(model)
        t_final = 10.0 / model.H
        for n in main.MODE_NUMBERS:
            with self.subTest(n=n):
                solution = solver.solve_W(n, main.DELTA, t_final)
                actual = PowerSpectrum.extract(solution).power
                expected = model.Analytic_power_spectrum(n, t_final)
                np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0)


if __name__ == "__main__":
    unittest.main()
