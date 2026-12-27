import unittest
from unittest.mock import patch

from data.agibotworld_dataset import AgiBotWorld
from data.lerobot_like_dataset import CustomLeRobotDataset as LeRobot
from data.libero_dataset import CustomLeRobotDataset as Libero


class RecaptionTests(unittest.TestCase):
    def test_repeated_sampling_keeps_the_original_candidate_weights(self):
        for dataset_type in (AgiBotWorld, LeRobot, Libero):
            with self.subTest(dataset=dataset_type.__module__):
                dataset = dataset_type.__new__(dataset_type)
                dataset.step_recap_map = {"lift": ["raise"]}
                dataset.task_recap_map = {"sort": ["organize"]}
                candidates = []

                def select(options, size):
                    candidates.append(list(options))
                    return [options[-1]]

                with patch("numpy.random.choice", side_effect=select), patch("random.randint", return_value=0):
                    for _ in range(2):
                        caption = dataset.get_long_recaption(["lift", "place"], "sort")
                        self.assertEqual(caption, "sort: lift, place")

                self.assertEqual(candidates, [["raise", "lift"], ["place"], ["organize", "sort"]] * 2)
                self.assertEqual(dataset.step_recap_map, {"lift": ["raise"]})
                self.assertEqual(dataset.task_recap_map, {"sort": ["organize"]})
