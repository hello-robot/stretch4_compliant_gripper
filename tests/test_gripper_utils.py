#!/usr/bin/env python3
"""
Unit tests for supporting every gripper (SG4 V1, SG4 V2, PJG) in calibration, and
for refusing to use a fingertip model with a gripper it was not calibrated on.
"""

import copy
import os
import tempfile
import unittest
from unittest import mock

import yaml

from stretch4_gripper_modeling_and_control import gripper_utils as gu


def sg4_params(v2):
    import stretch4_body.robot.robot_params_SE4 as P
    if v2:
        return 'eoa_wrist_dw4_tool_sg4_v2', 'stretch_gripper', P.SE4_stretch_gripper_DW4_v2
    return 'eoa_wrist_dw4_tool_sg4', 'stretch_gripper', P.SE4_stretch_gripper_DW4


def pjg_params():
    import stretch4_body.robot.robot_params_SE4 as P
    return 'eoa_wrist_dw4_tool_pg4', 'parallel_gripper', P.SE4_parallel_gripper_DW4


def gripper_info_for(tool, joint, device_params):
    """get_gripper_info() for a robot with the given tool, from stretch4_body's own params."""
    from stretch4_body.core.robot_params import RobotParams
    robot_params = {'robot': {'tool': tool}, joint: copy.deepcopy(device_params)}
    with mock.patch.object(RobotParams, 'get_params', return_value=({}, robot_params)):
        return gu.get_gripper_info(joint)


def write_model(path, gripper_info):
    """Writes a minimal fingertip model calibrated on gripper_info (None: a legacy model)."""
    low, high = (gripper_info or gu.LEGACY_GRIPPER_INFO)['position_range']
    spline = {'knots': [low, low, high, high], 'coeffs': [0.0, 0.01], 'degree': 1}
    fingertip = {'base_frame': [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                 'spline_u': spline, 'spline_v': spline, 'spline_theta': spline}
    metadata = {'robot_id': 'test'}
    if gripper_info is not None:
        metadata['gripper'] = gripper_info
    model = {
        'metadata': metadata,
        'model_type': 'PlanarFingertipModel',
        'plane_geometry': {'centroid': [0, 0, 0.1], 'normal': [0, 0, 1], 'X_plane': [1, 0, 0], 'Y_plane': [0, 1, 0]},
        'fingertips': {'left': fingertip, 'right': fingertip},
    }
    with open(path, 'w') as f:
        yaml.dump(model, f)


class TestGripperRanges(unittest.TestCase):
    def test_ranges_from_stretch4_body(self):
        v1 = gripper_info_for(*sg4_params(v2=False))
        v2 = gripper_info_for(*sg4_params(v2=True))
        pjg = gripper_info_for(*pjg_params())
        self.assertEqual(v1['position_key'], 'pos_pct')
        self.assertEqual(v1['position_range'], [-100.0, 300.0])
        self.assertEqual(v1['servo_id'], 23)
        self.assertEqual(v2['position_key'], 'pos_pct')
        self.assertEqual(v2['position_range'], [-100.0, 1056.25])
        self.assertEqual(v2['servo_id'], 26)
        self.assertEqual(pjg['position_key'], 'pos_mm')
        self.assertAlmostEqual(pjg['position_range'][0], 0.0, places=1)
        self.assertAlmostEqual(pjg['position_range'][1], 76.5, places=3)

    def test_legacy_metadata_is_sg4_v1(self):
        info = gu.gripper_info_from_metadata({'robot_id': 'x'})
        self.assertEqual(info['joint'], 'stretch_gripper')
        self.assertEqual(info['position_range'], [-100.0, 300.0])

    def test_gripper_position(self):
        self.assertEqual(gu.gripper_position({'pos_pct': 12.0}), 12.0)
        self.assertEqual(gu.gripper_position({'joint': 'parallel_gripper', 'pos_mm': 40.0}), 40.0)
        self.assertEqual(gu.gripper_position({'pos_mm': 40.0}, key='pos_mm'), 40.0)
        self.assertIsNone(gu.gripper_position({'pos_pct': 12.0}, key='pos_mm'))
        self.assertIsNone(gu.gripper_position(None))


class TestModelGripperGuard(unittest.TestCase):
    def setUp(self):
        self.v1 = gripper_info_for(*sg4_params(v2=False))
        self.v2 = gripper_info_for(*sg4_params(v2=True))
        self.pjg = gripper_info_for(*pjg_params())
        self.legacy = gu.gripper_info_from_metadata({})

    def test_matches(self):
        self.assertTrue(gu.gripper_matches(self.v1, self.v1))
        self.assertTrue(gu.gripper_matches(self.legacy, self.v1))
        self.assertTrue(gu.gripper_matches(self.v2, self.v2))
        self.assertTrue(gu.gripper_matches(self.pjg, self.pjg))
        self.assertFalse(gu.gripper_matches(self.legacy, self.v2))
        self.assertFalse(gu.gripper_matches(self.v1, self.v2))
        self.assertFalse(gu.gripper_matches(self.v2, self.v1))
        self.assertFalse(gu.gripper_matches(self.v1, self.pjg))
        self.assertFalse(gu.gripper_matches(self.v2, {'joint': None, 'tool': 'eoa_wrist_dw4_tool_nil'}))

    def test_stream_check(self):
        guard = gu.ModelGripperGuard(self.legacy, 'v1_model.yaml')
        guard.check_message({'robot_id': 'r', 'gripper_info': self.v1})
        with self.assertRaises(gu.GripperModelMismatchError):
            guard.check_message({'robot_id': 'r', 'gripper_info': self.v2})
        # A sender that does not report its gripper cannot be checked: warn, don't raise
        guard.check_message({'robot_id': 'r'})

    def test_model_load_on_v2_robot(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(gu, 'get_fitted_gripper_info', return_value=self.v2):
            from stretch4_gripper_modeling_and_control.fingertip_visualizer import FingertipVisualizer
            from stretch4_gripper_modeling_and_control.aruco_kinematic_validator import ArucoKinematicValidator
            paths = {}
            for name, info in [('legacy', None), ('v1', self.v1), ('v2', self.v2), ('pjg', self.pjg)]:
                paths[name] = os.path.join(d, f'{name}.yaml')
                write_model(paths[name], info)

            # Only the V2 model can be used on a robot with an SG4 V2
            model = FingertipVisualizer(paths['v2'])
            self.assertEqual(model.position_range, (-100.0, 1056.25))
            for name in ['legacy', 'v1', 'pjg']:
                with self.assertRaises(gu.GripperModelMismatchError, msg=name):
                    FingertipVisualizer(paths[name])
                with self.assertRaises(gu.GripperModelMismatchError, msg=name):
                    ArucoKinematicValidator(paths[name])

            # Offline inspection of any model is still allowed
            self.assertEqual(FingertipVisualizer(paths['legacy'], check_gripper=False).position_range, (-100.0, 300.0))

    def test_model_load_without_robot_params(self):
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(gu, 'get_fitted_gripper_info', return_value=None):
            from stretch4_gripper_modeling_and_control.fingertip_visualizer import FingertipVisualizer
            path = os.path.join(d, 'legacy.yaml')
            write_model(path, None)
            # Without robot params, the stream check is what protects the model
            model = FingertipVisualizer(path)
            with self.assertRaises(gu.GripperModelMismatchError):
                model.check_stream_message({'robot_id': 'r', 'gripper_info': self.v2})


if __name__ == '__main__':
    unittest.main()
