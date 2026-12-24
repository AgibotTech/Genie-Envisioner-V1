import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from scripts.get_statistics import get_statistics


def write_episode(path, offset):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = np.arange(5) + offset
    pd.DataFrame({
        "action": [[x] for x in rows],
        "observation.state": [[-x] for x in rows],
    }, index=rows).to_parquet(path)


@pytest.mark.parametrize("chunked", [False, True])
def test_dataset_root_keeps_episode_boundaries(tmp_path, chunked):
    for i in range(2):
        directory = tmp_path / "data"
        if chunked:
            directory = directory / "chunk-000"
        write_episode(directory / f"episode_{i:06d}.parquet", 100 * i)
    (tmp_path / "meta").mkdir()
    (tmp_path / "videos").mkdir()
    result = tmp_path / "stats.json"

    get_statistics(tmp_path, "demo", "joint", result, _filter=False)

    stats = json.loads(result.read_text())
    assert stats["demo_joint"]["mean"] == [52.0]
    assert stats["demo_state_joint"]["mean"] == [-52.0]
    assert stats["demo_delta_joint"]["mean"] == [1.0]
    assert stats["demo_delta_joint"]["std"] == [0.0]


def test_direct_directory_at_sample_limit(tmp_path):
    for i in range(2):
        write_episode(tmp_path / f"episode_{i:06d}.parquet", 100 * i)
    result = tmp_path / "stats.json"
    result.write_text("{}")
    with patch("numpy.random.choice") as choice:
        get_statistics(tmp_path, "demo", "joint", result, nrnd=2, _filter=False)
        choice.assert_not_called()
    assert json.loads(result.read_text())["demo_joint"]["mean"] == [52.0]


def test_sample_distinct_episodes(tmp_path):
    for i in range(3):
        write_episode(tmp_path / f"episode_{i:06d}.parquet", 100 * i)
    with patch("numpy.random.choice", wraps=np.random.choice) as choice:
        get_statistics(tmp_path, "demo", "joint", tmp_path / "stats.json", nrnd=2, _filter=False)
        assert choice.call_args.kwargs["replace"] is False


def test_missing_episodes(tmp_path):
    with pytest.raises(ValueError, match="No Parquet episodes"):
        get_statistics(tmp_path, "demo", "joint", tmp_path / "stats.json")
