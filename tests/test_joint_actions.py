import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np

from data.utils.get_actions import parse_h5


class JointActionsTest(unittest.TestCase):
    def test_joint_episode_without_explicit_slices(self):
        with tempfile.TemporaryDirectory() as tmp:
            episode = Path(tmp) / "episode.h5"
            with h5py.File(episode, "w") as data:
                data["state/joint/position"] = [[1, 9], [3, 8], [7, 2]]
                data["state/effector/position"] = [[0, 1], [1, 0], [1, 1]]

            rows = np.array([[1, 0, 9, 1], [3, 1, 8, 0], [7, 1, 2, 1]])
            for history, indices in [(1, [0, 1, 2]), (2, [0, 0, 1, 2]), (0, [1, 2])]:
                with self.subTest(history=history):
                    kwargs = {} if history == 1 else {"delta_act_sidx": history}
                    actions, deltas = parse_h5(
                        episode, action_space="joint", n_arm_joints=1, **kwargs
                    )
                    np.testing.assert_array_equal(actions, rows[indices])
                    np.testing.assert_array_equal(deltas, [[2, 1, -1, 0], [4, 1, -6, 1]])

    def test_empty_joint_episode(self):
        with tempfile.TemporaryDirectory() as tmp:
            episode = Path(tmp) / "empty.h5"
            with h5py.File(episode, "w") as data:
                data["state/joint/position"] = np.empty((0, 14))
                data["state/effector/position"] = np.empty((0, 2))
            with self.assertRaisesRegex(ValueError, "empty episode"):
                parse_h5(episode, action_space="joint")
