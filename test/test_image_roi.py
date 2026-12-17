# test_image_roi.py - Image.roi

import numpy as np
import spectralign


def make():
    return spectralign.Image(np.arange(40 * 50, dtype=np.float32).reshape(40, 50))


def test_roi_extracts_the_window():
    img = make()
    win = img.roi((5, 6, 10, 8))
    assert isinstance(win, spectralign.Image)
    assert win.shape == (8, 10)
    assert np.array_equal(np.array(win), np.array(img)[6:14, 5:15])


def test_roi_accepts_a_list_and_the_whole_image():
    img = make()
    win = img.roi([0, 0, 50, 40])
    assert np.array_equal(np.array(win), np.array(img))
