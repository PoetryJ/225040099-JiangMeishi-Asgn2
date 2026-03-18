import os.path as osp

import cv2
import numpy as np


_DEFAULT_WINDOW_SIZE = 31

def imread_unicode(path):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img

def imwrite_unicode(path, img):
    ext = osp.splitext(path)[1]
    success, encoded_img = cv2.imencode(ext, img)
    if not success:
        return False
    encoded_img.tofile(path)
    return True

def _compute_histogram(img):
    hist = np.zeros(256, dtype=np.int64)
    values, counts = np.unique(img, return_counts=True)
    hist[values] = counts
    return hist


def _build_equalization_lut_from_hist(hist, total_pixels):
    cdf = np.cumsum(hist).astype(np.float64) / float(total_pixels)
    lut = np.clip(np.rint(255.0 * cdf), 0, 255).astype(np.uint8)
    return lut


def histogram_equalization(img):
    """Returns the image after histogram equalization.
    Args:
        img: the input image to be executed for histogram equalization.
    Returns:
        res_img: the output image after histogram equalization.
    """
    if img is None:
        raise ValueError("img must not be None.")
    if img.ndim != 2:
        raise ValueError("histogram_equalization expects a grayscale image.")

    hist = _compute_histogram(img)
    lut = _build_equalization_lut_from_hist(hist, img.size)
    res_img = lut[img]
    return res_img


def _local_histogram_equalization_with_window(img, window_size=_DEFAULT_WINDOW_SIZE, padding_mode="reflect"):
    if img is None:
        raise ValueError("img must not be None.")
    if img.ndim != 2:
        raise ValueError("local_histogram_equalization expects a grayscale image.")
    if window_size % 2 == 0 or window_size <= 0:
        raise ValueError("window_size must be a positive odd integer.")

    pad = window_size // 2
    if padding_mode == "reflect":
        padded = np.pad(img, ((pad, pad), (pad, pad)), mode="reflect")
    elif padding_mode == "replicate":
        padded = np.pad(img, ((pad, pad), (pad, pad)), mode="edge")
    elif padding_mode == "zero":
        padded = np.pad(img, ((pad, pad), (pad, pad)), mode="constant", constant_values=0)
    else:
        raise ValueError("padding_mode must be one of {'reflect', 'replicate', 'zero'}.")

    h, w = img.shape
    res_img = np.zeros_like(img)
    window_area = window_size * window_size

    for y in range(h):
        for x in range(w):
            patch = padded[y:y + window_size, x:x + window_size]
            hist = _compute_histogram(patch)
            lut = _build_equalization_lut_from_hist(hist, window_area)
            res_img[y, x] = lut[img[y, x]]

    return res_img


def local_histogram_equalization(img):
    """Returns the image after local histogram equalization.
    Args:
        img: the input image to be executed for local histogram equalization.
    Returns:
        res_img: the output image after local histogram equalization.
    """
    res_img = _local_histogram_equalization_with_window(img, window_size=_DEFAULT_WINDOW_SIZE, padding_mode="reflect")
    return res_img


if __name__ == "__main__":
    root_dir = osp.dirname(osp.abspath(__file__))
    img = imread_unicode(osp.join(root_dir, "moon.png"))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    res_hist_equalization = histogram_equalization(img)
    res_local_hist_equalization = local_histogram_equalization(img)

    save_path1 = osp.join(root_dir, "HistEqualization.jpg")
    save_path2 = osp.join(root_dir, "LocalHistEqualization.jpg")
    ok = imwrite_unicode(save_path1, res_hist_equalization)
    ok2 = imwrite_unicode(save_path2, res_local_hist_equalization)

