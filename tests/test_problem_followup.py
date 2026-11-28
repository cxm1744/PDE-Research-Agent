"""Check problem intake and the mathematical screening of three-grid evidence."""

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from services.research_case import ResearchSpec
from services.research_followup import spatial_evidence
from services.research_problem import intake_problem, problem_differences, resolve_problem
from services.research_study import FinalField


class IntakeTests(unittest.TestCase):
    def read(self, name):
        return intake_problem((ROOT / "examples/research" / name).read_text(encoding="utf-8"))

    def test_four_problem_categories(self):
        for name, status, exact, diagnostic in (
            ("intake_exact.json", "supported", True, "matched"),
            ("periodic_problem.json", "supported", False, "matched"),
            ("intake_missing.json", "needs_information", None, "missing_conditions"),
            ("intake_unsupported.json", "unsupported", None, "unsupported_equation"),
        ):
            with self.subTest(input=name):
                _, result = self.read(name)
                self.assertEqual((result.status, result.diagnostic), (status, diagnostic))
                self.assertEqual(result.specification.has_exact if result.specification else None, exact)

    def test_contradiction_and_proposed_physical_change_are_distinct(self):
        request, matched = self.read("periodic_problem.json")
        from services.research_initial import VelocityComponents

        wrong = request.model_copy(update={"initial": VelocityComponents(kind="velocity",u="sin(2*pi*x/Lx)",v="0")})
        refusal = resolve_problem(wrong)
        self.assertEqual(refusal.diagnostic, "contradictory_conditions")
        self.assertIn("divergence", refusal.detail)
        candidate = ResearchSpec.model_validate(matched.specification.model_dump() | {"end_time": 0.2})
        self.assertEqual(problem_differences(matched.specification, candidate),
                         {"final_time": {"requested": 0.1, "proposed": 0.2}})


def _field(n, value):
    velocity = np.zeros((n, n, 3))
    velocity[..., 0] = value
    return FinalField(velocity, np.full((n, n), 1/n**2))


class FollowupMathTests(unittest.TestCase):
    def test_common_grid_observed_order_for_known_second_order_error(self):
        levels = [_field(n, 1 + 1/n**2) for n in (1, 2, 4)]
        evidence = spatial_evidence(*levels)
        self.assertTrue(evidence["screening_passed"])
        self.assertAlmostEqual(evidence["candidate_order"], 2.0)

    def test_projection_sensitive_order_is_not_accepted(self):
        fine = _field(4, 1 + 0.1/3)
        fine.velocity[1:3, 1:3, 0] = 0.9
        evidence = spatial_evidence(_field(1, 1.4), _field(2, 1.1), fine)
        self.assertFalse(evidence["screening_passed"])
        self.assertIsNone(evidence["candidate_order"])
        self.assertTrue(any("transfer" in reason for reason in evidence["reasons"]))


if __name__ == "__main__":
    unittest.main()
