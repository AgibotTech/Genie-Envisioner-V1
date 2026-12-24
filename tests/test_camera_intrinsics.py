import pytest
import torch

from data.utils.utils import intrinsic_transform, intrinsic_transform_batch


@pytest.mark.parametrize("original, target, expected", [
    ((4, 8), (4, 4), (1.0, 1.0)),
    ((8, 4), (4, 4), (3.0, -1.0)),
    ((4, 8), (4, 11), (4.0, 1.0)),
])
def test_center_crop_offsets(original, target, expected):
    camera = torch.tensor([[8., 0., 3.], [0., 6., 1.], [0., 0., 1.]])
    result = intrinsic_transform(camera, original, target, "center_crop_resize")
    torch.testing.assert_close(result[:2, 2], torch.tensor(expected))
    batch = intrinsic_transform_batch(camera[None], original, target, "center_crop_resize")
    torch.testing.assert_close(batch[0], result)


def test_resize_rounds_the_long_side_before_center_crop():
    camera = torch.tensor([[7., 0., 3.5], [0., 3., 1.5], [0., 0., 1.]])
    # Resize the short side to 4, truncating the long side to 9. Crop two columns on the left.
    result = intrinsic_transform(camera, (3, 7), (4, 6), "center_crop_resize")
    expected = torch.tensor([[9., 0., 2.5], [0., 4., 2.], [0., 0., 1.]])
    torch.testing.assert_close(result, expected)
    batch = intrinsic_transform_batch(camera[None], (3, 7), (4, 6), "center_crop_resize")
    torch.testing.assert_close(batch[0], expected)
