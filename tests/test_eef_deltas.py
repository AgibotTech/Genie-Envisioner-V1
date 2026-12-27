import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from data.utils.get_actions import parse_h5


class EefDeltaTest(unittest.TestCase):
    def test_first_delta_does_not_wrap_to_the_end_of_the_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            episode = Path(tmp) / "episode.h5"
            positions = np.zeros((4, 2, 3))
            positions[:, 0, 0] = [1, 3, 6, 10]
            positions[:, 1, 1] = [10, 9, 7, 4]
            yaw = [178, 179, -179, -175]
            rotations = Rotation.from_euler("z", np.array(yaw)[:, None], degrees=True).as_quat()
            grippers = np.array([[0, 1], [1, 0], [0, 0], [1, 1]])
            with h5py.File(episode, "w") as data:
                data["state/end/position"] = positions
                data["state/end/orientation"] = np.stack([rotations, rotations], axis=1)
                data["state/effector/position"] = grippers

            for selection, expected, first_step in (
                (None, [1, 2, 3], [2, -1, 1]),
                ([2, 3], [2, 3], [3, -2, 2]),
                ([2], [2], [3, -2, 2]),
                ([0, 1], [0, 1], [0, 0, 0]),
            ):
                with self.subTest(selection=selection):
                    actions, deltas = parse_h5(episode, slices=selection, delta_act_sidx=0)
                    np.testing.assert_allclose(actions[:, 0], positions[expected, 0, 0])
                    np.testing.assert_allclose(deltas[0, [0, 8]], first_step[:2])
                    np.testing.assert_allclose(np.rad2deg(deltas[0, 5]), first_step[2], atol=1e-5)
                    np.testing.assert_array_equal(deltas[:, [6, 13]], grippers[expected])
