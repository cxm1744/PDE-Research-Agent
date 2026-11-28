"""Check original-condition and numerical stability guards for generated recipes."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from services.research_generated_algorithm import AlgorithmRecipe,Problem,extract_explicit_problem,solve,verify_recipe


QUESTION=("我在二维 [0,2]×[0,1] 跑温度方程 dt(T)=0.07*lap(T)，无源。左右周期；上下采用齐次 Dirichlet，温度始终为 0。"
          "初始 T=sin(pi*x)*sin(pi*y)。24×20 格，dt=0.002，结束于 0.24 秒。")


def recipe(top="odd_reflection",method="rk4"):
    return AlgorithmRecipe.model_validate({
        "grid":"cell_centered_cartesian","axes":[
            {"axis":"x","stencil":"centered_second_derivative","boundary_handler":"wrap"},
            {"axis":"y","stencil":"centered_second_derivative","boundary_handler":top}],
        "evolution":method,"rationale":"Respect the explicitly declared boundary conditions.",
    })


class GeneratedAlgorithmTests(unittest.TestCase):
    def test_mixed_boundary_matches_analytic_heat_eigenmode(self):
        p=extract_explicit_problem(QUESTION)
        numeric=solve(p,recipe())
        self.assertEqual(p.boundaries,("periodic","dirichlet_zero"))
        self.assertEqual(numeric["time"][-1],.24)
        reference=np.sin(np.pi*numeric["x"])*np.sin(np.pi*numeric["y"])*math.exp(-2*np.pi**2*.07*.24)
        self.assertLess(np.linalg.norm(numeric["field"][-1]-reference)/np.linalg.norm(reference),.005)

    def test_model_must_not_relabel_fixed_walls_as_periodic(self):
        with self.assertRaisesRegex(ValueError,"changes"):
            verify_recipe(extract_explicit_problem(QUESTION),recipe("wrap"))

    def test_benchmark_extraction_does_not_ignore_force_or_unknown_text(self):
        with self.assertRaisesRegex(ValueError,"No independently verified"):
            extract_explicit_problem(QUESTION+"加常数源 1。")

    def test_unstable_time_increment_stops(self):
        original=extract_explicit_problem(QUESTION)
        p=Problem.model_validate(original.model_dump()|{"dt":.024})
        with self.assertRaisesRegex(ValueError,"stability"):
            verify_recipe(p,recipe(method="explicit_euler"))

    def test_other_boundary_pair_composes_different_operator(self):
        source=QUESTION.replace("上下采用齐次 Dirichlet，温度始终为 0","上下零法向导数").replace("sin(pi*y)","cos(pi*y)")
        trial=solve(extract_explicit_problem(source),recipe("even_reflection"))
        self.assertLess(trial["history"][-1]["relative_l2_error"],.005)


if __name__=="__main__":
    unittest.main()
