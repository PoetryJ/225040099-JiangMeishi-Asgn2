import os.path as osp

import cv2
import numpy as np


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

def _build_gaussian_kernel(kernel_size, sigma):
    if kernel_size % 2 == 0 or kernel_size <= 0:
        raise ValueError("kernel_size must be a positive odd integer.")
    if sigma <= 0:
        raise ValueError("sigma must be positive.")

    radius = kernel_size // 2
    ax = np.arange(-radius, radius + 1, dtype=np.float64)
    xx, yy = np.meshgrid(ax, ax)
    kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    kernel /= np.sum(kernel)
    return kernel.astype(np.float64)


def _pad_image(img, pad, padding_mode):
    if padding_mode == "reflect":
        return np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    if padding_mode == "replicate":
        return np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    if padding_mode == "zero":
        return np.pad(img, ((pad, pad), (pad, pad), (0, 0)), mode="constant", constant_values=0)
    raise ValueError("padding_mode must be one of {'reflect', 'replicate', 'zero'}.")


def _gaussian_filter_impl(img, kernel_size, sigma, padding_mode="reflect"):
    if img is None:
        raise ValueError("img must not be None.")
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("img must be an RGB/BGR image with shape (H, W, 3).")

    img_float = img.astype(np.float64)
    kernel = _build_gaussian_kernel(kernel_size, sigma)
    pad = kernel_size // 2
    padded = _pad_image(img_float, pad, padding_mode)

    h, w, c = img.shape
    res_img = np.zeros((h, w, c), dtype=np.float64)

    for y in range(h):
        for x in range(w):
            patch = padded[y:y + kernel_size, x:x + kernel_size, :]
            weighted = patch * kernel[:, :, None]
            res_img[y, x, :] = np.sum(weighted, axis=(0, 1))

    return np.clip(np.rint(res_img), 0, 255).astype(img.dtype)


def gaussian_filter(img, kernel_size, sigma):
    """Returns the image after Gaussian filter.
    Args:
        img: the input image to be Gaussian filtered.
        kernel_size: the kernel size in both the X and Y directions.
        sigma: the standard deviation in both the X and Y directions.
    Returns:
        res_img: the output image after Gaussian filter.
    """
    res_img = _gaussian_filter_impl(img, kernel_size, sigma, padding_mode="reflect")
    return res_img


if __name__ == "__main__":
    root_dir = osp.dirname(osp.abspath(__file__))
    img = imread_unicode(osp.join(root_dir, "Lena-RGB.jpg"))
    kernel_size = 5
    sigma = 1
    res_img = gaussian_filter(img, kernel_size, sigma)

    save_path = osp.join(root_dir, "gaussian_result.jpg")
    ok = imwrite_unicode(save_path, res_img)