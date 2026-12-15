import itertools
import unittest

import numpy as np

from experiments.grasp_demo.placement import PlacementError, resolve_placement


class PlacementTest(unittest.TestCase):
    def setUp(self):
        self.height, self.width = 25, 27
        self.intrinsic = np.array([[180.0, 7.0, 13.0], [0.0, 210.0, 12.0], [0.0, 0.0, 1.0]])
        self.pose = np.diag([1.0, -1.0, -1.0, 1.0])
        self.pose[:3, 3] = (0.2, 0.1, 2.0)
        self.instances = np.full((self.height, self.width), 8, dtype=np.int32)
        self.vertices = np.array(list(itertools.product((-0.03, 0.03), (-0.04, 0.04), (-0.01, 0.06))))
        self.rotation = np.eye(3)
        self.click = (0.5, 0.5)

    def _depth(self, tilt_deg=0.0, height=1.0):
        angle = np.deg2rad(tilt_deg)
        normal = np.array([-np.sin(angle), 0, np.cos(angle)])
        rows, cols = np.indices((self.height, self.width))
        pixels = np.stack((cols, rows, np.ones_like(rows)), axis=-1)
        rays = pixels @ np.linalg.inv(self.intrinsic).T @ self.pose[:3, :3].T
        depth = ((np.array([0.0, 0.0, height]) - self.pose[:3, 3]) @ normal) / (rays @ normal)
        return depth, normal

    def _place(self, depth, **kwargs):
        return resolve_placement(
            depth, self.instances, self.intrinsic, self.pose, self.click, self.vertices,
            self.rotation, **kwargs,
        )

    def test_unprojects_off_center_pixel_from_an_oblique_camera(self):
        angle = np.deg2rad(25)
        camera_tilt = np.array([
            [np.cos(angle), 0, np.sin(angle)], [0, 1, 0], [-np.sin(angle), 0, np.cos(angle)]
        ])
        self.pose[:3, :3] = camera_tilt @ self.pose[:3, :3]
        col, row = 11, 14
        self.click = ((col + 0.5) / self.width, (row + 0.5) / self.height)
        depth, _ = self._depth()
        ray = self.pose[:3, :3] @ np.linalg.solve(self.intrinsic, [col, row, 1])
        clicked = self.pose[:3, 3] + depth[row, col] * ray

        position = self._place(depth)

        np.testing.assert_allclose(position[:2], clicked[:2])
        self.assertAlmostEqual(position[2], 1.015)

    def test_preserves_orientation_and_applies_clearance_to_all_vertices_on_a_slope(self):
        self.rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        depth, normal = self._depth(30)
        position = self._place(depth)

        plane_origin = np.array([0.0, 0.0, 1.0])
        placed_vertices = self.vertices @ self.rotation.T + position
        clearances = ((placed_vertices - plane_origin) @ normal) / normal[2]
        self.assertAlmostEqual(clearances.min(), 0.005)
        np.testing.assert_allclose(position[:2], self.pose[:2, 3])

    def test_rejects_slope_above_limit(self):
        depth, _ = self._depth(40.0)
        with self.assertRaisesRegex(PlacementError, "30 degrees"):
            self._place(depth)

    def test_rejects_a_clicked_robot_or_movable_instance(self):
        depth, _ = self._depth()
        with self.assertRaisesRegex(PlacementError, "movable objects and the robot"):
            self._place(depth, blocked_instance_ids={8})

    def test_rejects_overlap_with_other_actor_bounds(self):
        self.rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        depth, _ = self._depth()
        disjoint = (np.array([0.5, 0.6, 1.02]), np.array([0.6, 0.7, 1.03]))
        overlapping = (np.array([0.19, 0.05, 1.02]), np.array([0.21, 0.06, 1.03]))

        self._place(depth, occupied_bounds=[disjoint])
        with self.assertRaisesRegex(PlacementError, "would overlap"):
            self._place(depth, occupied_bounds=[disjoint, overlapping])

    def test_rejects_background_nonfinite_depth_and_outside_clicks(self):
        depth, _ = self._depth()
        center = (self.height // 2, self.width // 2)
        self.instances[center] = 0
        with self.assertRaisesRegex(PlacementError, "visible support"):
            self._place(depth)
        self.instances[center] = 8
        depth[center] = np.nan
        with self.assertRaisesRegex(PlacementError, "visible support"):
            self._place(depth)
        self.click = (1.1, 0.5)
        with self.assertRaisesRegex(PlacementError, "inside the scene"):
            self._place(depth)

    def test_nearby_depths_must_belong_to_clicked_support_instance(self):
        depth, _ = self._depth()
        self.instances.fill(9)
        self.instances[self.height // 2, self.width // 2] = 8
        with self.assertRaisesRegex(PlacementError, "more visible area"):
            self._place(depth)


if __name__ == "__main__":
    unittest.main()
