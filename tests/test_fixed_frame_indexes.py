from types import SimpleNamespace

import pytest

from data.lerobot_like_dataset import CustomLeRobotDataset


@pytest.mark.parametrize(
    "memory,start,frames,actions",
    [
        ([1, 2], 3, [1, 2, 3, 5], [1, 2, 3, 4, 5, 6]),
        ([1], 4, [1, 4, 6], [1, 4, 5, 6, 7]),
        ([-1, 2, 9], 6, [0, 2, 7, 6, 7], [0, 2, 7, 6, 7, 7, 7]),
    ],
)
def test_fixed_indexes_prepend_memory_before_sampled_frames(memory, start, frames, actions):
    config = SimpleNamespace(
        fix_mem_idx=memory, fix_sidx=start, action_chunk=4, video_temporal_stride=2,
    )
    video, action = CustomLeRobotDataset.get_frame_indexes(config, total_frames=8)
    assert video == frames
    assert action == actions
