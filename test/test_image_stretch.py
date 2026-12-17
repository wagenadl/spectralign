# test_image_stretch.py - Image.stretch and Image.stretched

import numpy as np
import spectralign


def make(n=100):
    rng = np.random.default_rng(1)
    return spectralign.Image(rng.random((n, n)) * 3 + 5)


def test_stretch_clips_the_requested_percentage():
    img = make()
    N = img.size
    perc = 1
    ilo = int(.01 * perc * N)
    ihi = int((1 - .01 * perc) * N)
    img.stretch(perc)
    assert img.min() == 0 and img.max() == 1
    # the lowest ILO pixels and the pixel at rank ILO become black; the pixels from rank IHI up become white
    assert np.count_nonzero(img == 0) == ilo + 1
    assert np.count_nonzero(img == 1) == N - ihi


def test_stretch_default_percentage():
    img = make()
    img.stretch()
    assert img.min() == 0 and img.max() == 1


def test_stretched_returns_a_copy():
    img = make()
    before = np.array(img)
    out = img.stretched(1)
    assert np.array_equal(np.array(img), before)
    assert out.min() == 0 and out.max() == 1
