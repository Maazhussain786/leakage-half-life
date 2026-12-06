"""Per-image hand-crafted features. Every feature is a fixed formula; nothing is learned."""
import cv2
import imagehash
import numpy as np
from joblib import Parallel, delayed
from PIL import Image
from skimage.feature import hog

from .config import abspath


def image_features(path, fcfg):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"cannot read {path}")
    pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    hs = fcfg["hash_size"]
    ph = imagehash.phash(pil, hash_size=hs).hash.flatten()
    dh = imagehash.dhash(pil, hash_size=hs).hash.flatten()

    g = fcfg["gray_size"]
    gray = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (g, g), interpolation=cv2.INTER_AREA)
    h = fcfg["hog"]
    hog_vec = hog(gray / 255.0, orientations=h["orientations"],
                  pixels_per_cell=(h["pixels_per_cell"],) * 2,
                  cells_per_block=(h["cells_per_block"],) * 2,
                  block_norm=h["block_norm"], feature_vector=True)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, fcfg["hsv_bins"], [0, 180, 0, 256, 0, 256]).flatten()
    hist /= hist.sum()                                   # L1 normalisation
    return ph, dh, hog_vec.astype(np.float32), hist.astype(np.float32), gray


def compute_features(samples, cfg, n_jobs=-1):
    """Feature arrays aligned with the rows of `samples`."""
    out = Parallel(n_jobs=n_jobs, batch_size=64)(
        delayed(image_features)(abspath(p), cfg["features"]) for p in samples["payload"])
    ph, dh, hg, hs, gr = zip(*out)
    return {"phash": np.stack(ph).astype(bool), "dhash": np.stack(dh).astype(bool),
            "hog": np.stack(hg), "hist": np.stack(hs), "gray": np.stack(gr)}


def classifier_matrix(F, idx=None):
    """HOG (1,764) + HSV histogram (256) = 2,020-d input for the classifiers."""
    sel = slice(None) if idx is None else idx
    return np.hstack([F["hog"][sel], F["hist"][sel]]).astype(np.float64)
