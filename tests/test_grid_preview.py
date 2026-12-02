import numpy as np
import pytest

from cht_shorelines.grid_preview import preview_initial_grid


def test_preview_methods_on_open_coastline():
    coast = np.array([[0, 0], [100, 0], [100, 100]], dtype=float)
    split = preview_initial_grid([coast], 30, 1)[0]
    np.testing.assert_allclose(split, [[0, 0], [100 / 3, 0], [200 / 3, 0],
                                       [100, 0], [100, 100 / 3],
                                       [100, 200 / 3], [100, 100]])
    uniform = preview_initial_grid([coast], 50, 2)[0]
    np.testing.assert_allclose(
        uniform, [[0, 0], [50, 0], [100, 0], [100, 50], [100, 100]]
    )


def test_preview_rejects_unsupported_and_invalid_inputs():
    coast = np.array([[0, 0], [100, 0]])
    for spacing in (0, -1, float("nan")):
        with pytest.raises(ValueError, match="spacing"):
            preview_initial_grid([coast], spacing, 2)
    with pytest.raises(ValueError, match="Split/merge and Uniform"):
        preview_initial_grid([coast], 10, 0)
    with pytest.raises(ValueError, match="distinct"):
        preview_initial_grid([[[0, 0], [100, 0], [0, 0]]], 10, 2)
    with pytest.raises(ValueError, match="short"):
        preview_initial_grid([[[0, 0], [1, 0], [100, 0]]], 10, 1)
    with pytest.raises(ValueError, match="size|50,000"):
        preview_initial_grid([coast], 0.0001, 2)


@pytest.mark.parametrize("method", [1, 2])
def test_preview_closed_coastline_preserves_closure(method):
    coast = np.array([[0, 0], [100, 0], [100, 100], [0, 100], [1, 1]], dtype=float)
    original = coast.copy()
    result = preview_initial_grid([coast], 50, method)[0]
    np.testing.assert_array_equal(result[0], result[-1])
    np.testing.assert_array_equal(coast, original)
