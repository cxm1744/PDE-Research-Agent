"""Offline behavior checks for the research route and native delivery evidence."""

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from services.research_case import ResearchRoute, ResearchSpec, check_delivery, exact_energy, exact_fields
from services.research_initial import sample_initial
from services.research_study import FinalField, compare_fields, study_plan, study_recommendation


class ResearchTests(unittest.TestCase):
    @staticmethod
    def custom(initial, **overrides):
        return ResearchSpec.model_validate({
            'benchmark': 'periodic_2d', 'length': 2, 'length_y': 1, 'viscosity': 0.02,
            'end_time': 0.1, 'cells_per_axis': 24, 'cells_y': 16,
            'initial_condition': initial, **overrides,
        })

    def test_streamfunction_generates_periodic_velocity_on_a_rectangle(self):
        spec = self.custom({'kind': 'streamfunction', 'psi': 'sin(2*pi*x/Lx)*sin(2*pi*y/Ly)'})
        points = np.array([[0.5, 0.0, 0.5], [2.5, 1.0, 0.5]])
        actual = sample_initial(spec.initial_condition, *spec.domain_sides, points)
        np.testing.assert_allclose(actual, [[2*math.pi, 0, 0], [2*math.pi, 0, 0]], atol=1e-12)
        self.assertEqual(spec.cell_counts, (24, 16))
        self.assertFalse(spec.has_exact)

    def test_direct_velocity_requires_periodicity_and_zero_divergence(self):
        accepted = self.custom({'kind': 'velocity', 'u': 'sin(2*pi*y/Ly)', 'v': 'cos(2*pi*x/Lx)'})
        self.assertTrue(accepted.periodic)
        for initial in (
            {'kind': 'velocity', 'u': 'sin(pi*y/Ly)', 'v': '0'},
            {'kind': 'velocity', 'u': 'sin(2*pi*x/Lx)', 'v': '0'},
            {'kind': 'velocity', 'u': 'sin(y*y)', 'v': '0'},
            {'kind': 'streamfunction', 'psi': '(1).real'},
        ):
            with self.subTest(initial=initial), self.assertRaises(ValidationError):
                self.custom(initial)

    def test_study_changes_one_control_and_preserves_physical_output_spacing(self):
        base = self.custom({'kind': 'streamfunction', 'psi': 'sin(2*pi*x/Lx)*sin(2*pi*y/Ly)'}, write_every=5)
        plans = study_plan(base, 'both')
        self.assertEqual(list(plans), ['baseline', 'grid-fine', 'time-fine'])
        grid, time = plans['grid-fine'], plans['time-fine']
        self.assertEqual(grid.cell_counts, (48, 32))
        self.assertEqual(grid.delta_t, base.delta_t)
        self.assertEqual(time.cell_counts, base.cell_counts)
        self.assertEqual(time.delta_t, base.delta_t / 2)
        for spec in plans.values():
            self.assertEqual(spec.end_time, base.end_time)
            self.assertEqual(spec.viscosity, base.viscosity)
            self.assertEqual(spec.initial_condition, base.initial_condition)
            self.assertEqual(spec.output_interval * spec.delta_t, base.output_interval * base.delta_t)
        with self.assertRaisesRegex(ValueError, 'experiment limits'):
            study_plan(self.custom(base.initial_condition.model_dump(), cells_per_axis=40), 'grid')

    def test_grid_difference_compares_volume_averages_and_handles_zero_reference(self):
        coarse = FinalField(np.array([[[1., 0., 0.], [2., 0., 0.]]]), np.ones((1, 2)))
        u = np.zeros((2, 4, 3))
        u[:, :, 0] = [0, 2, 2, 4]
        reference = FinalField(u, np.full((2, 4), .25))
        comparison = compare_fields(coarse, reference)
        self.assertAlmostEqual(comparison['absolute_l2_difference'], 1)
        self.assertAlmostEqual(comparison['relative_l2_difference'], 1 / math.sqrt(10))
        self.assertEqual(comparison['comparison_method'], 'volume_average_to_baseline')
        zero = compare_fields(coarse, FinalField(np.zeros_like(u), reference.volumes))
        self.assertIsNone(zero['relative_l2_difference'])
        self.assertIn('absolute L2', study_recommendation({'grid-fine': zero}, .01))

    def test_bounded_benchmark_and_write_schedule(self):
        spec = ResearchSpec(benchmark='taylor_green_2d', end_time=0.15, delta_t=0.005, write_every=20)
        self.assertEqual(spec.output_interval, 10)
        with self.assertRaises(ValidationError):
            ResearchSpec(benchmark='abc_3d', dimension=2, end_time=0.5)
        with self.assertRaises(ValidationError):
            ResearchSpec(benchmark='cavity_2d', end_time=0.503, delta_t=0.005)
        with self.assertRaises(ValidationError):
            ResearchRoute.model_validate({'status': 'unsupported', 'message': 'No solver',
                                          'specification': spec.model_dump()})

    def test_transient_cavity_reference_is_not_invented(self):
        spec = ResearchSpec(benchmark='cavity_2d', end_time=0.1)
        with self.assertRaises(ValueError):
            exact_fields(spec, np.zeros((1, 3)), 0.1)

    def test_exact_energy_matches_periodic_cell_centers(self):
        for problem in ('taylor_green_2d', 'abc_3d'):
            with self.subTest(problem=problem):
                spec = ResearchSpec(benchmark=problem, end_time=0.5, cells_per_axis=8)
                n, dx = spec.cells_per_axis, spec.domain_length / spec.cells_per_axis
                axis = (np.arange(n) + 0.5) * dx
                xyz = np.meshgrid(axis, axis, axis if spec.ndim == 3 else [0.5])
                centers = np.column_stack([a.ravel() for a in xyz])
                u, _ = exact_fields(spec, centers, 0.5)
                self.assertTrue(math.isclose(0.5 * dx**spec.ndim * float(np.sum(u*u)), exact_energy(spec, 0.5),
                                             rel_tol=1e-12))

    def test_solver_finish_does_not_replace_delivery_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            (case / 'log.icoFoam').write_text('Time = 0.5s\nEnd\n')
            output = case / '0.5'
            output.mkdir()
            (output / 'U').write_text('FoamFile { class volVectorField; }\ninternalField uniform (1 0 0);\n')
            no_pressure = check_delivery(case, 0.5, 4, [])
            self.assertEqual(no_pressure['status'], 'failed')
            self.assertEqual(no_pressure['verified_fields'], ['U'])
            (output / 'p').write_text('FoamFile { class volScalarField; }\ninternalField uniform 0;\n')
            self.assertEqual(check_delivery(case, 0.5, 4, [])['status'], 'passed')
            self.assertEqual(check_delivery(case, 1.0, 4, [])['status'], 'failed')
            self.assertEqual(check_delivery(case, 0.5, 4, [{'error': 'failed'}])['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
