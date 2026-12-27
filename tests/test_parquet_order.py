import io
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from data.lerobot_like_dataset import CustomLeRobotDataset as LeRobot
from data.libero_dataset import CustomLeRobotDataset as Libero


def load_pair(loader, path, nested):
    dataset = loader.__new__(loader)
    dataset.dataset = [("unused", None, path, "example", None, None, "pick", 2)]
    dataset.action_key, dataset.state_key = "action", "state"
    dataset.action_type = "absolute"
    dataset.valid_cam = ["camera"]
    dataset.valid_act_dim = dataset.valid_sta_dim = None
    dataset.n_previous = 1
    dataset.extra_parquet_index = nested
    dataset.get_transform = lambda: (None, None, None)
    dataset.get_frame_indexes = lambda length: ([0, 1], [0, 1])
    dataset.get_action_bias_std = lambda domain: (0, 1)
    dataset.get_action_q01_q99 = lambda domain: (0, 1)
    dataset.seek_mp4 = lambda *args: None
    dataset.transform_video = lambda video, *args: (video, None)
    dataset.normalize_video = lambda video, transform: video
    return dataset.get_batch(0)


class ParquetOrderTests(unittest.TestCase):
    def test_index_labels_do_not_reorder_actions_or_states(self):
        frame = io.BytesIO()
        Image.new("RGB", (2, 2)).save(frame, format="PNG")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "episode.parquet"
            for loader, nested in ((LeRobot, False), (Libero, False), (Libero, True)):
                def column(a, b):
                    return [[[a]], [[b]]] if nested else [[a], [b]]

                data = pd.DataFrame({
                    "action": column(0.1, 0.2),
                    "state": column(0.3, 0.4),
                    "camera": [{"bytes": frame.getvalue()}] * 2,
                })
                data.to_parquet(path)
                _, actions, _, state = load_pair(loader, path, nested)
                for labels in ([1, 0], [12, 13]):
                    with self.subTest(loader=loader.__module__, nested=nested, labels=labels):
                        data.set_axis(labels).to_parquet(path)
                        _, actual_actions, _, actual_state = load_pair(loader, path, nested)
                        torch.testing.assert_close(actual_actions, actions)
                        torch.testing.assert_close(actual_state, state)
