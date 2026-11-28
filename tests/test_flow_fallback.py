"""Tests for compiling model methods without rewriting the source problem."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from services.research_flow_fallback import (FlowMethod, compile_method, design_flow_method,
                                             parse_flow_source, run_flow_algorithm)


QUESTION=("二维域 [0,3]×[0,1.2]，均为周期边界。不可压 NS，nu=0.014，压力零均值，"
          "速度初值为常量 (0.15,-0.03)，每个点持续受体力 (0.06,0.04)。"
          "24×16，dt=0.004，终止于 0.28 秒，8 步存一次。")
CHOICE={"method":"projection_mac","advection":"centered","diffusion":"explicit","rationale":"显式扩散限制适用。"}


class FlowFallbackTests(unittest.TestCase):
    def test_added_physics_cannot_fall_through_into_an_existing_solver(self):
        with self.assertRaisesRegex(ValueError,"没有完整匹配"):
            parse_flow_source(QUESTION+"另外加入随空间变化的第三项。")

    def test_incompatible_and_unstable_model_choices_are_rejected(self):
        parsed=parse_flow_source(QUESTION.replace("nu=0.014","nu=2"))
        with self.assertRaisesRegex(ValueError,"显式扩散"):
            compile_method(parsed,FlowMethod.model_validate(CHOICE))
        wrong={"method":"hllc_ssprk3","advection":None,"diffusion":None,"rationale":"可压算法"}
        with self.assertRaisesRegex(ValueError,"交错网格"):
            compile_method(parsed,FlowMethod.model_validate(wrong))

    @patch("services.research_reviewed_flow_report.report")
    @patch("services.research_flow_fallback._call_json",return_value=(
        json.dumps(CHOICE|{"rationale":"说明。"*100}),{"calls":1}))
    def test_unregistered_parameters_compile_and_run_the_full_pde(self, call, report):
        facts=parse_flow_source(QUESTION)
        plan=design_flow_method(QUESTION,facts,{"status":"no_match"})["flow_algorithm"]
        call.assert_called_once()
        self.assertEqual(call.call_args.args[0],QUESTION)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"run"
            proof=run_flow_algorithm(QUESTION,plan,out)
            self.assertLess(proof["comparison"]["relative_l2"]["velocity"],1e-12)
            with np.load(out/"snapshots.npz",allow_pickle=False) as snapshots:
                self.assertEqual(list(snapshots["steps"]),[0,8,16,24,32,40,48,56,64,70])
                np.testing.assert_allclose(snapshots["velocity"][-1].mean(axis=(1,2)),[.1668,-.0188],atol=1e-12)
            report.assert_called_once()

    def test_rejects_altered_execution_inputs_before_launch(self):
        facts=parse_flow_source(QUESTION)
        doc=compile_method(facts,FlowMethod.model_validate(CHOICE))
        from hashlib import sha256
        plan={"question_sha256":sha256(QUESTION.encode()).hexdigest(),"source_conditions":facts,
              "method_selection":CHOICE,"configuration":doc|{"force":[0,0]}}
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"run"
            with self.assertRaisesRegex(ValueError,"配置与原题"):
                run_flow_algorithm(QUESTION,plan,out)
            self.assertFalse(out.exists())
