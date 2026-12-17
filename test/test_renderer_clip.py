# test_renderer_clip.py - Renderer(clip=True): clip to the intersection of all tiles

import numpy as np
import spectralign


def test_rigid_clip_true_is_the_intersection():
    # tile 1 covers x, y in [0, 32), tile 2 covers [5, 37): they share [5, 32), 27 x 27 pixels
    rnd = spectralign.Renderer(rigid={1: (0, 0), 2: (5, 5)}, tilesize=(32, 32), clip=True)
    assert tuple(rnd.size) == (27, 27)
    assert tuple(rnd.pmin) == (5, 5) and tuple(rnd.pmax) == (32, 32)
    rnd.render(1, spectralign.Image(np.ones((32, 32))))
    rnd.render(2, spectralign.Image(np.ones((32, 32))))
    assert rnd.image.shape == (27, 27)
    assert np.allclose(rnd.image, 1)


def test_rigid_clip_true_keeps_the_pixels_of_the_overlap():
    a = np.arange(32 * 32, dtype=np.float32).reshape(32, 32)
    rnd = spectralign.Renderer(rigid={1: (0, 0), 2: (5, 5)}, tilesize=(32, 32), clip=True, blend=0)
    rnd.render(1, spectralign.Image(a))
    # tile 1 shows through in the overlap: model pixel (x, y) is tile pixel (x + 5, y + 5)
    assert np.array_equal(np.array(rnd.image), a[5:, 5:])


def test_rigid_clip_true_with_one_tile_is_that_tile():
    rnd = spectralign.Renderer(rigid={1: (3, 4)}, tilesize=(20, 10), clip=True)
    assert tuple(rnd.size) == (20, 10)


def test_clip_box_still_works():
    rnd = spectralign.Renderer(rigid={1: (0, 0), 2: (5, 5)}, tilesize=(32, 32), clip=[2, 3, 10, 12])
    assert tuple(rnd.size) == (10, 12)


def test_clip_box_renders_only_the_box():
    a = np.arange(32 * 32, dtype=np.float32).reshape(32, 32)
    rnd = spectralign.Renderer(rigid={1: (0, 0)}, tilesize=(32, 32), clip=[2, 3, 10, 12], blend=0)
    rnd.render(1, spectralign.Image(a))
    assert rnd.image.shape == (12, 10)
    assert np.array_equal(np.array(rnd.image), a[3:15, 2:12])


def test_affine_clip_true_is_the_intersection():
    afm = {1: spectralign.Affine.translator((0, 0)), 2: spectralign.Affine.translator((5, 5))}
    rnd = spectralign.Renderer(affine=afm, tilesize=(32, 32), clip=True)
    assert tuple(rnd.size) == (27, 27)
    rnd.render(1, spectralign.Image(np.ones((32, 32))))
    rnd.render(2, spectralign.Image(np.ones((32, 32))))
    assert rnd.image.shape == (27, 27)
