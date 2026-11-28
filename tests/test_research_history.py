"""Check that archived parents and original results survive later runs."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from services.research_history import append_run, prepare_study_run


def fixture(path,kappa):
    path.mkdir()
    d={"source":"generated_algorithm","status":"delivered","terminal":{"time":.2},
       "next":"只加密网格做对照。",
       "problem":{"lx":2,"ly":1,"nx":20,"ny":10,"dt":.002,"end":.2,
                  "boundaries":["periodic","dirichlet_zero"],"field":"T","initial":"sin(pi*y)",
                  "diffusivity":kappa}}
    (path/"results.json").write_text(json.dumps(d),encoding="utf-8")
    (path/"research_report.pdf").write_bytes(b"original report marker")
    return path


class ResearchHistoryTests(unittest.TestCase):
    @patch("services.research_history_report.write_revision")
    def test_fork_keeps_other_history_and_parent_recommendation(self, write):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            study=root/"study"
            for index,k in enumerate((.05,.07,.06),1):
                src=fixture(root/f"input-{index}",k)
                append_run(study,src,parent="R001" if index==3 else None,follow=index==3)
            runs=json.loads((study/"study.json").read_bytes())["runs"]
            self.assertEqual([r["id"] for r in runs],["R001","R002","R003"])
            self.assertEqual(runs[-1]["parent"],"R001")
            self.assertEqual(runs[-1]["changes"],[{"setting":"coefficients.diffusivity","before":.05,"after":.06}])
            self.assertEqual(runs[-1]["followed_recommendation"],"只加密网格做对照。")
            self.assertEqual((study/runs[1]["path"]/"research_report.pdf").read_bytes(),b"original report marker")

    @patch("services.research_history_report.write_revision")
    def test_failed_revision_restores_incoming_run_and_keeps_old_latest(self, write):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            study=root/"study"
            append_run(study,fixture(root/"base",.05))
            snapshot=(study/"study.json").read_bytes()
            pending,parent=prepare_study_run(study)
            fixture(pending,.07)
            write.side_effect=ValueError("PDF render problem")
            with self.assertRaisesRegex(ValueError,"PDF render"):
                append_run(study,pending,adopt=True,parent=parent)
            self.assertTrue((pending/"results.json").is_file())
            self.assertEqual((study/"study.json").read_bytes(),snapshot)
            self.assertFalse((study/".update.lock").exists())
