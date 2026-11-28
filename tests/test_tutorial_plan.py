"""Grounded normalization tests independent of a paid model call."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from services.research_tutorial_plan import normalize_explicit_notation
from services.research_vof_box import closed_dam_from_source


class TutorialPlanTests(unittest.TestCase):
    def test_rectangular_endpoints_can_be_reformatted_but_not_replaced(self):
        raw={"route":"walls","wall":{"box":[0,3,0,1]}}
        fixed,changes=normalize_explicit_notation(raw,"二维 [0,3]×[0,1] 平壁间流动")
        self.assertEqual(fixed["wall"]["box"],[3,1])
        self.assertEqual(changes[0]["source"],"[0,3]×[0,1]")
        unsupported,changes=normalize_explicit_notation(raw,"二维 [0,4]×[0,1] 平壁间流动")
        self.assertEqual(unsupported,raw)
        self.assertEqual(changes,[])

    def test_square_bounds_require_explicit_power_notation(self):
        raw={"route":"walls","wall":{"box":[0,.1]}}
        yes,_=normalize_explicit_notation(raw,"方腔 [0,0.1]^2")
        no,_=normalize_explicit_notation(raw,"区域 [0,0.1]")
        self.assertEqual(yes["wall"]["box"],[.1,.1])
        self.assertEqual(no,raw)

    def test_closed_dam_does_not_drop_a_new_boundary_condition(self):
        valid=("请算二维水气两相不可压 NS 的封闭溃坝，矩形 [0,1]×[0,0.6]，四壁静止无滑移、体积分数零法向梯度。"
               "水和空气密度 998 与 1.2，动力黏度 0.001 与 0.000018，表面张力 0.072，重力 (0,-9.81)。"
               "初始 [0,0.25]×[0,0.4] 是水，其余空气，速度 0，初始静水压、顶点表压为 0。"
               "压力用对应固壁通量条件。网格 60×36，dt=0.001，算到 0.3 秒。")
        self.assertEqual(closed_dam_from_source(valid)["wx"],.25)
        self.assertIsNone(closed_dam_from_source(valid+"另把右边设为出口。"))


if __name__=="__main__":
    unittest.main()
