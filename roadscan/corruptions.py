"""Image corruptions for the robustness study: what a real dashcam deals with.
Each takes a BGR uint8 image and severity 1-3. All are classic image filters."""
import cv2
import numpy as np


def gaussian_blur(img, s):  # out of focus
    return cv2.GaussianBlur(img, (0, 0), [1.0, 2.0, 3.5][s - 1])


def motion_blur(img, s):  # car moving fast, horizontal-ish streak kernel
    k = [7, 13, 21][s - 1]
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(img, -1, kernel)


def low_light(img, s):  # dusk / night: gamma darkening + sensor noise
    g = [1.8, 2.5, 3.5][s - 1]
    dark = (255 * (img / 255.0) ** g).astype(np.float32)
    noise = np.random.default_rng(0).normal(0, [3, 5, 8][s - 1], img.shape)
    return np.clip(dark + noise, 0, 255).astype(np.uint8)


def gaussian_noise(img, s):
    n = np.random.default_rng(0).normal(0, [8, 16, 28][s - 1], img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def rain(img, s):  # streaks + slight blur + lower contrast
    rng = np.random.default_rng(0)
    h, w = img.shape[:2]
    layer = np.zeros((h, w), np.float32)
    for _ in range([300, 700, 1400][s - 1]):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        L = int(rng.integers(8, 20))
        cv2.line(layer, (x, y), (x + 2, y + L), 1.0, 1)
    layer = cv2.GaussianBlur(layer, (3, 3), 0)
    out = cv2.GaussianBlur(img, (3, 3), 0).astype(np.float32) * [0.9, 0.8, 0.7][s - 1]
    out += layer[..., None] * 120 + [10, 20, 30][s - 1]
    return np.clip(out, 0, 255).astype(np.uint8)


def jpeg(img, s):  # heavy compression from cheap cameras or uploads
    q = [30, 15, 7][s - 1]
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


CORRUPTIONS = {"gaussian_blur": gaussian_blur, "motion_blur": motion_blur, "low_light": low_light,
               "noise": gaussian_noise, "rain": rain, "jpeg": jpeg}
