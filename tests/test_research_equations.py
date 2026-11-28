"""Exercise equation-level fidelity and pre-solve refusal."""

import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from services.research_equations import intake_equations
from services.research_scalar import scalar_plans, solve_scalar
from services.research_scalar_spec import exact_scalar, ScalarPeriodicSpec


class EquationIntakeTests(unittest.TestCase):
    def read(self, name):
        return (ROOT / "examples/research" / name).read_text(encoding="utf-8")

    def test_rearranged_equation_preserves_source_and_matching_data(self):
        original = json.loads(self.read("equations_rearranged.json"))
        problem, intake, audit = intake_equations(json.dumps(original))
        self.assertEqual(intake.status, "supported")
        self.assertEqual(problem.viscosity, .018)
        self.assertEqual(problem.initial.model_dump(), original["initial"])
        self.assertEqual(problem.final_time, .12)
        self.assertEqual(audit["original_equations"], original["equations"])
        self.assertEqual(audit["interpretation"]["native_fields"], {"w": "U", "q": "p"})
        source = audit["interpretation"]["viscosity_sources"][0]
        self.assertEqual((source["side"], source["text"], source["parameters"]), ("right", "nu*lap(w)", ["nu"]))

    def test_missing_viscosity_and_fourth_order_stay_distinct(self):
        for name, status, diagnostic, source in (
            ("equations_missing_nu.json", "needs_information", "missing_parameter", "nu*lap(w)"),
            ("equations_fourth_order.json", "unsupported", "unsupported_equation_term", "biharmonic(w)"),
        ):
            with self.subTest(input=name):
                problem, result, trace = intake_equations(self.read(name))
                self.assertIsNone(problem)
                self.assertEqual((result.status, result.diagnostic), (status, diagnostic))
                self.assertEqual(trace["blocked_source"]["text"], source)

    def test_nonzero_forcing_is_not_omitted_and_coupling_must_match(self):
        base = json.loads(self.read("equations_rearranged.json"))
        for equation, diagnostic in (
            ("dt(w) + grad(q) = nu*lap(w) - advect(w,w) + f", "unsupported_equation_term"),
            ("dt(w) + grad(q) = nu*lap(w) - advect(w,w) + 1e-60", "unsupported_equation_term"),
            ("dt(w) + grad(q) = nu*lap(w) - advect(v,w)", "unsupported_coupling"),
            ("dt(w) + grad(q) = -nu*lap(w) - advect(w,w)", "unsupported_viscosity"),
        ):
            with self.subTest(equation=equation):
                _, result, _ = intake_equations(json.dumps(base | {"equations": [equation, "div(w)=0"]}))
                self.assertEqual((result.status, result.diagnostic), ("unsupported", diagnostic))

    def test_ambiguous_duplicate_data_cannot_pass_in_as_executable(self):
        raw = self.read("equations_rearranged.json").replace('"nu": 0.018', '"nu": 0.018, "nu": 0.04')
        _, result, _ = intake_equations(raw)
        self.assertEqual((result.status, result.diagnostic), ("needs_information", "invalid_input"))
        self.assertIn("Duplicate", result.detail)

    def test_different_scalar_operator_sets_select_the_same_backend(self):
        for name, wanted in (
            ("equations_scalar_transport.json", (.7, 0, .025, -.4)),
            ("equations_scalar_drift_growth.json", (0, -.35, 0, .12)),
        ):
            with self.subTest(name=name):
                _, intake, trace = intake_equations(self.read(name))
                self.assertEqual(intake.status, "supported")
                s = intake.specification
                self.assertIsInstance(s, ScalarPeriodicSpec)
                self.assertEqual(trace["interpretation"]["backend"], "openfoam_periodic_scalar")
                self.assertEqual((s.drift_x, s.drift_y, s.diffusivity, s.reaction), wanted)

    def test_scalar_contract_rejects_boundary_sign_and_coupling_changes(self):
        data = json.loads(self.read("equations_scalar_transport.json"))
        for change, diagnostic in (
            ({"boundary": "no_slip"}, "unsupported_boundary"),
            ({"parameters": data["parameters"] | {"kappa": -.025}}, "unsupported_diffusivity"),
            ({"equations": ["dt(theta) = kappa*lap(other)"]}, "unsupported_coupling"),
        ):
            with self.subTest(change=change):
                _, result, _ = intake_equations(json.dumps(data | change))
                self.assertEqual((result.status, result.diagnostic), ("unsupported", diagnostic))

    def test_dense_periodic_translation_matches_independent_formula(self):
        _, result, _ = intake_equations(self.read("equations_scalar_drift_growth.json"))
        spec = result.specification
        x, y, time, snapshots = solve_scalar(spec)
        t = spec.end_time
        shifted_y = y + .35*t
        analytical = np.exp(.12*t) * (np.cos(2*np.pi*x/3 + np.pi*shifted_y) + .2*np.sin(2*np.pi*shifted_y))
        np.testing.assert_allclose(exact_scalar(spec,x,y,t), analytical, atol=1e-12)
        self.assertAlmostEqual(float(time[-1]), t)
        self.assertLess(np.linalg.norm(snapshots[-1] - analytical) / np.linalg.norm(analytical), .03)

    def test_scalar_study_changes_one_numerical_setting_per_trial(self):
        _, result, _ = intake_equations(self.read("equations_scalar_transport.json"))
        spec = result.specification
        plans = scalar_plans(spec, "both")
        self.assertEqual(plans["grid-fine"].delta_t, spec.delta_t)
        self.assertEqual(plans["grid-fine"].nx, 2*spec.nx)
        self.assertEqual(plans["time-fine"].nx, spec.nx)
        self.assertEqual(plans["time-fine"].delta_t, spec.delta_t/2)


if __name__ == "__main__":
    unittest.main()
