import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from research_tutorial_cli import automatic_fallback, execute_fallback
from services import research_openfoam_library as native
from services import research_openfoam_extra as extra
from services.research_case import read_field


class OpenFOAMOnlyTests(unittest.TestCase):
    def setUp(self):
        self.cases=json.loads((ROOT/"benchmarks/research/openfoam_only_v3.json").read_bytes())

    def test_checked_cpp_must_keep_the_reaction_and_diffusion_terms(self):
        config=native.source_configuration(self.cases["gold"][3]["question"])
        code=native.default_code(config)
        native.checked_code(config,code)
        with self.assertRaises(ValueError):
            native.checked_code(config,code|{"equation_cpp":code["equation_cpp"].replace(" - fvm::Sp(reaction,T)","")})
        with self.assertRaises(ValueError):
            native.checked_code(config,code|{"fv_schemes":code["fv_schemes"]+'\n#include "unreviewed"'})

    def test_unsupported_pde_does_not_match_a_scalar_backend(self):
        question=self.cases["challenge"][-1]["question"]
        with self.assertRaises(ValueError):
            native.source_configuration(question.replace("圆周固定 c=0","圆周固定 c=1"))

    def test_force_buoyancy_shock_and_disk_source_contracts(self):
        dataset=self.cases["gold"]+self.cases["challenge"]
        questions={row["id"]:row["question"] for row in dataset if "question" in row}
        expected={"N10":"pdeForcedFoam","M07":"pdeBuoyantFoam",
                  "M08":"rhoCentralFoam","M10":"pdeAllenCahnFoam"}
        self.assertEqual({k:native.source_configuration(questions[k])["solver"] for k in expected},expected)
        cfg=native.source_configuration(questions["N10"])
        code=native.default_code(cfg)|{"equation_cpp":extra.EXPRESSIONS["pdeForcedFoam"]}
        native.checked_code(cfg,code)
        with self.assertRaises(ValueError):
            native.checked_code(cfg,code|{"equation_cpp":extra.MOMENTUM})

    def test_shock_initial_thermodynamic_state_and_transport_match_original(self):
        import re
        q=self.cases["challenge"][7]["question"]
        cfg=native.source_configuration(q)
        with tempfile.TemporaryDirectory() as tmp:
            c=Path(tmp)
            (c/"0").mkdir()
            (c/"constant").mkdir()
            extra._physical_and_fields(c,cfg,np.array([[.1,.05,.5],[.8,.05,.5]]))
            p=read_field(c/"0/p",1,2)[:,0]
            T=read_field(c/"0/T",1,2)[:,0]
            np.testing.assert_allclose(p/T,[1.02,.18],rtol=1e-12)
            text=(c/"constant/physicalProperties").read_text(encoding="utf-8")
            number=lambda name:float(re.search(rf"\b{name}\s+([0-9.eE+-]+);",text)[1])
            self.assertAlmostEqual(number("mu"),.0011)
            self.assertAlmostEqual(number("mu")*number("Cp")/number("Pr"),.0022)

    def test_old_python_plan_cannot_start_a_solver(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/"out"
            with self.assertRaisesRegex(ValueError,"没有通过"):
                execute_fallback(self.cases["gold"][0]["question"],{"flow_algorithm":{}},out)
            self.assertFalse(out.exists())

    def test_step_uses_icofoam_and_burgers_uses_a_pressure_free_extension(self):
        step=native.source_configuration(self.cases["challenge"][5]["question"])
        burgers=native.source_configuration(self.cases["challenge"][8]["question"])
        self.assertEqual(step["solver"],"icoFoam")
        self.assertEqual(step["flow"]["step"],[1.4,.8])
        self.assertEqual(burgers["solver"],"pdeBurgersFoam")
        self.assertRaises(ValueError,native.checked_code,burgers,{"fv_schemes":native.default_code(step)["fv_schemes"],
                          "equation_cpp":"fvm::ddt(U) + fvm::div(phi,U)","rationale":"遗漏了对流修正"})

    def test_native_solver_failure_can_retry_once_and_preserves_first_attempt(self):
        with tempfile.TemporaryDirectory() as folder:
            out=Path(folder)/"run"
            plan={"configuration":{"solver":"icoFoam"},"code":{"fv_schemes":"old"}}
            repair={"configuration":plan["configuration"],"code":{"fv_schemes":"new"},"usage":{"calls":1}}
            def execute(_, pkg, path, library):
                path.mkdir()
                if pkg["openfoam_plan"]==plan:
                    log=path/"log.icoFoam"
                    log.write_text("synthetic diagnostic",encoding="utf-8")
                    raise native.NativeStageError("icoFoam",log,"失败")
                return {}
            with patch("research_tutorial_cli.execute_fallback",side_effect=execute) as solve, \
                    patch.object(native,"make_plan",return_value=repair) as model:
                self.assertEqual(automatic_fallback("original",{"openfoam_plan":plan},out,allow_repair=True),0)
            audit=json.loads((out/"intake_plan.json").read_bytes())
            self.assertEqual(solve.call_count,2)
            model.assert_called_once_with("original",plan["configuration"],feedback="synthetic diagnostic")
            self.assertTrue((Path(audit["attempts"][0]["saved_first_attempt"])/"log.icoFoam").is_file())
