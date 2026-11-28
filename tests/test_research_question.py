"""Check source grounding, review isolation, and net directional coefficients."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from services.research_equations import intake_equations
from services.research_question import materialize_draft, parse_question, question_submission, read_review_plan
from services.research_scalar_spec import cell_centres, exact_scalar


class GroundingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (ROOT / "examples/research/question_directional_diffusion.txt").read_bytes()

    def test_source_spans_and_independent_directional_reference(self):
        parsed = parse_question(self.raw)
        submission, audit = question_submission(parsed)
        self.assertEqual(audit["mode"], "rules")
        for spans in audit["known_source_spans"].values():
            for span in spans:
                self.assertEqual(parsed.text[span["start"]:span["end"]], span["quote"])
        _, result, traced = intake_equations(submission.decode())
        spec = result.specification
        self.assertEqual(traced["interpretation"]["effective_diffusivity"], {"x": "3/200", "y": "1/25"})
        self.assertEqual(spec.diffusion_axes, (.015, .04))
        x, y = cell_centres(spec)
        t = .1
        direct = .2 + np.exp(-t*(.015*np.pi**2 + .04*(2*np.pi)**2))*np.sin(np.pi*(x-.35*t))*np.cos(2*np.pi*y)
        np.testing.assert_allclose(exact_scalar(spec, x, y, t), direct, atol=1e-12)

    def test_unmatched_lines_and_conflicting_times_cannot_be_ignored(self):
        for suffix, diagnostic in (("体力需要根据实验条件再决定。\n", "unconfirmed_original_text"),
                                   ("算到 t=0.2。\n", "contradictory_conditions")):
            with self.subTest(suffix=suffix):
                source, result = question_submission(parse_question(self.raw + suffix.encode()))
                self.assertIsNone(source)
                self.assertEqual(result["diagnostic"], diagnostic)

    def test_review_binds_to_text_and_cannot_change_known_facts(self):
        prefix = self.raw.replace("算到 t=0.1。".encode(), "请把 0.1 秒作为结束时刻。".encode())
        parsed = parse_question(prefix)
        candidate = dict(parsed.known, final_time=.1)
        proposal = {"submission": candidate, "unresolved": [], "evidence": [
            {"field": "final_time", "quote": "请把 0.1 秒作为结束时刻。"},
            {"field": "bounds", "quote": "fabricated quote"},
        ]}
        draft = materialize_draft(parsed, proposal, {"calls": 1})
        self.assertEqual(draft["candidate_fields_without_quotes"],
                         sorted(set(candidate) - {"final_time"}))
        self.assertEqual(len(draft["evidence"]), 1)
        with self.assertRaisesRegex(ValueError, "exact question"):
            question_submission(parse_question(prefix+b"\n"), draft)
        source, audit = question_submission(parsed, draft)
        self.assertEqual(audit["mode"], "user_review")
        self.assertEqual(json.loads(source)["final_time"], .1)
        modified = draft | {"submission": candidate | {"parameters": candidate["parameters"] | {"k": .06}}}
        source, rejected = question_submission(parsed, modified)
        self.assertIsNone(source)
        self.assertIn("parameters.k", rejected["differences"])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_review_plan('{"version":1,"version":1}')

    def test_net_backward_diffusion_is_rejected(self):
        source, result = question_submission(parse_question(self.raw.replace(b"correction=0.025", b"correction=0.05")))
        self.assertIsNone(source)
        self.assertEqual(result["diagnostic"], "unsupported_diffusivity")


if __name__ == "__main__":
    unittest.main()
