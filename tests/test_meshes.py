import numpy as np
import pytest

from spfdm.meshes import LAYER_TYPES, MESH_TYPES, bakhvalov_one_sided, make_mesh


@pytest.mark.parametrize("kind", MESH_TYPES)
@pytest.mark.parametrize("layer", LAYER_TYPES)
@pytest.mark.parametrize("a", [1e-1, 1e-3, 1e-6, 1e-10])
@pytest.mark.parametrize("n", [8, 32, 256])
def test_mesh_is_valid(kind, layer, a, n):
    x = make_mesh(kind, n, a, layer)
    assert x.shape == (n + 1,)
    assert x[0] == 0.0 and x[-1] == 1.0
    assert np.all(np.diff(x) > 0), "nodes must be strictly increasing"


@pytest.mark.parametrize("kind", ["shishkin", "bakhvalov"])
def test_symmetric_layers_give_symmetric_meshes(kind):
    for layer in ("both", "interior"):
        x = make_mesh(kind, 64, 1e-4, layer)
        np.testing.assert_allclose(x, 1.0 - x[::-1], atol=1e-14)


def test_right_layer_mirrors_left_layer():
    left = make_mesh("shishkin", 32, 1e-3, "left")
    right = make_mesh("shishkin", 32, 1e-3, "right")
    np.testing.assert_allclose(right, 1.0 - left[::-1])


def test_shishkin_transition_point():
    n, a, sigma = 64, 1e-4, 2.0
    x = make_mesh("shishkin", n, a, "left", sigma=sigma)
    tau = sigma * a * np.log(n)
    assert x[n // 2] == pytest.approx(tau)
    np.testing.assert_allclose(np.diff(x[: n // 2 + 1]), tau / (n // 2))


def test_bakhvalov_grading():
    """Steps grow monotonically and the outer (tangent-line) part is uniform."""
    n, a = 512, 1e-3
    h = np.diff(bakhvalov_one_sided(n, a))
    assert np.all(np.diff(h) >= -1e-10 * h.max())
    outer = h[-n // 4:]
    np.testing.assert_allclose(outer, outer[0], rtol=1e-9)
    assert h[0] < 10 * 2 * a / n * 2  # first step resolves the layer: O(sigma * a / (q N))


def test_wide_layer_falls_back_to_uniform():
    np.testing.assert_allclose(make_mesh("bakhvalov", 16, 0.5, "left"), np.linspace(0, 1, 17))
    np.testing.assert_allclose(make_mesh("shishkin", 16, 0.5, "left"), np.linspace(0, 1, 17))


def test_invalid_arguments():
    with pytest.raises(ValueError):
        make_mesh("shishkin", 15, 1e-3, "left")  # odd N
    with pytest.raises(ValueError):
        make_mesh("chebyshev", 16, 1e-3, "left")
    with pytest.raises(ValueError):
        make_mesh("shishkin", 16, 1e-3, "middle")
