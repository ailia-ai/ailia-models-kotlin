"""Write the YOLOX-S and Detic inputs in the same way as the ailia-models samples.

python3 prepare_inputs.py <ailia-models directory> <output directory>
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def yolox(image):
    """yolox_utils.preproc: fit into 640 x 640 keeping the aspect ratio, pad with 114, BGR, CHW."""
    height, width = image.shape[:2]
    ratio = min(640 / height, 640 / width)
    resized = cv2.resize(image, (int(width * ratio), int(height * ratio)), interpolation=cv2.INTER_LINEAR)
    padded = np.full((640, 640, 3), 114, np.uint8)
    padded[: resized.shape[0], : resized.shape[1]] = resized
    return padded.transpose(2, 0, 1)[None].astype(np.float32)


def detic(image):
    """detic.preprocess: 600 x 800 for desk.jpg, RGB, CHW."""
    resized = Image.fromarray(image[:, :, ::-1]).resize((800, 600), Image.BILINEAR)
    return np.asarray(resized).transpose(2, 0, 1)[None].astype(np.float32)


def read(path):
    image = cv2.imread(str(path))
    if image is None:
        sys.exit(f"Cannot read {path}")
    return image


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    samples, out = Path(sys.argv[1]) / "object_detection", Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    yolox(read(samples / "yolox/input.jpg")).tofile(out / "yolox_s_image.bin")
    desk = read(samples / "detic/desk.jpg")
    detic(desk).tofile(out / "detic_image.bin")
    np.array(desk.shape[:2], np.int64).tofile(out / "detic_im_hw.bin")


if __name__ == "__main__":
    main()
