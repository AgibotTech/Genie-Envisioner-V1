from types import SimpleNamespace

import pytest

from data import agibotworld_dataset, lerobot_like_dataset, libero_dataset


@pytest.mark.parametrize("dataset", [
    agibotworld_dataset.AgiBotWorld,
    lerobot_like_dataset.CustomLeRobotDataset,
    libero_dataset.CustomLeRobotDataset,
])
@pytest.mark.parametrize("history", [0, 1, 3, 4])
def test_random_memory_keeps_the_last_observation(dataset, history, monkeypatch):
    config = SimpleNamespace(
        fix_mem_idx=None, fix_sidx=None, action_chunk=4, video_temporal_stride=2,
        n_previous=4, sample_n_frames=4 + history, previous_pick_mode="random",
        ignore_seek=False,
    )
    monkeypatch.setattr("random.randint", lambda low, high: 12)
    video, action = dataset.get_frame_indexes(config, total_frames=20)
    # Repeat the earliest available frame on the left, reserving the last
    # memory slot for the observation immediately before the action chunk.
    first = 8 - history
    memory = [first] * (4 - history) + list(range(first, 8))
    assert video == memory + [9, 11]
    assert action == memory + [8, 9, 10, 11]
