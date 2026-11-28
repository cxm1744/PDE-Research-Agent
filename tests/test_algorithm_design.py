"""Exercise the design path independently of network and solver execution."""

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))

from research_tutorial_cli import main
from services.research_algorithm_design import draft_algorithm_fallback, propose_algorithm_design
from services.research_generated_algorithm import AlgorithmRecipe


QUESTION = "二维周期不可压动量方程，保留恒定体力 (0.04,0)，压力零均值。"
USAGE = {"calls":1,"total_tokens":600}
DESIGN = {
    "method":"有限体积投影法",
    "mesh_and_space":"在周期网格上离散完整动量方程，加入原题恒定体力。",
    "initial_and_boundary":"按原题初值，面通量采用周期配对。",
    "time_and_coupling":"先预测动量，求压力并去均值，再校正速度。",
    "verification":"检查质量守恒和动量平衡。",
    "missing_conditions":[],
    "source_conditions":[{"kind":"equation","quote":"恒定体力 (0.04,0)"},
                         {"kind":"time","quote":"结束于 1 秒"}],
}


class AlgorithmDesignTests(unittest.TestCase):
    @patch("services.research_algorithm_design._call_json", return_value=(json.dumps(DESIGN),USAGE))
    def test_reports_only_existing_source_quotes_as_matched(self, call):
        advice = propose_algorithm_design(QUESTION)
        self.assertFalse(advice["executable"])
        self.assertEqual(advice["source_audit"]["matched"][0]["quote"], "恒定体力 (0.04,0)")
        self.assertEqual(advice["source_audit"]["unmatched"][0]["kind"], "time")
        self.assertIn("time",advice["source_audit"]["unquoted_kinds"])
        self.assertEqual(call.call_args.args[0],QUESTION)

    @patch("services.research_algorithm_design._call_json", return_value=(json.dumps(DESIGN),USAGE))
    @patch("research_tutorial_cli._call_json", return_value=(
        '{"route":"reference_only","search_hint":"icoFoam","unresolved":["unsupported force"]}', USAGE))
    @patch("research_tutorial_cli.find_reference", return_value={"status":"selected","solver":"icoFoam","case":"cavity"})
    @patch("research_tutorial_cli.execute_verified")
    def test_default_draft_designs_the_original_but_confirmation_cannot_launch(self, execute, search, intake, design):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            question, draft, output = root/"question.txt", root/"draft.json", root/"run"
            question.write_text(QUESTION,encoding="utf-8")
            with patch.dict(os.environ,{"FOAM_TUTORIALS":temp}), patch.object(sys,"argv",[
                "cli","--question",str(question),"--draft",str(draft),
            ]):
                self.assertEqual(main(),0)
            saved = json.loads(draft.read_text(encoding="utf-8"))
            self.assertEqual(saved["algorithm_design"]["status"],"design_only")
            self.assertNotIn("generated_algorithm",saved)
            design.assert_called_once()
            self.assertEqual(design.call_args.args[0],QUESTION)
            with patch.dict(os.environ,{"FOAM_TUTORIALS":temp}), patch.object(sys,"argv",[
                "cli","--question",str(question),"--confirmed-plan",str(draft),"--output",str(output),
            ]):
                self.assertEqual(main(),2)
            self.assertFalse(output.exists())
            execute.assert_not_called()

    @patch("services.research_algorithm_design._call_json")
    @patch("services.research_generated_algorithm.suggest_algorithm")
    def test_supported_diffusion_still_uses_the_executable_recipe(self, recipe, advisory):
        q = ("我在二维 [0,2]×[0,1] 跑温度方程 dt(T)=0.07*lap(T)，无源。"
             "左右周期；上下采用齐次 Dirichlet，温度始终为 0。"
             "初始 T=sin(pi*x)*sin(pi*y)。24×20 格，dt=0.002，结束于0.24秒。")
        recipe.return_value = (AlgorithmRecipe.model_validate({
            "grid":"cell_centered_cartesian","evolution":"explicit_euler","rationale":"按原题固定步长。",
            "axes":[{"axis":axis,"stencil":"centered_second_derivative","boundary_handler":handler}
                    for axis,handler in (("x","wrap"),("y","odd_reflection"))],
        }),USAGE)
        plan = draft_algorithm_fallback(q,{"status":"no_match"})
        self.assertIn("generated_algorithm",plan)
        self.assertNotIn("algorithm_design",plan)
        advisory.assert_not_called()


if __name__=="__main__":
    unittest.main()
