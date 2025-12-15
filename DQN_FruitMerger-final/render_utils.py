"""
Utility functions for rendering and overlaying images in RGBA format, primarily for game visualization.

Includes:
- Alpha blending and covering of foreground images onto background (`mix`, `cover`)
- Rectangle intersection computation (`intersectRect`)
- Centered multi-line text rendering (`putText2`)
- Inverse-color text rendering for better contrast (`putInverseColorText`)

These functions modify images in-place and are intended for real-time game or GUI rendering with OpenCV.
"""
from __future__ import annotations
from collections.abc import Callable
import cv2
import numpy as np

def mix(background: np.ndarray, foreground: np.ndarray, alpha: float = 1.0) -> None:
    """
    Mix foreground image onto background image, modifying background inplace.

    Args:
        background: RGBA background image (modified inplace)
        foreground: RGBA foreground image
        alpha: Alpha blending factor (0.0 to 1.0)
    """
    alpha_back = background[:, :, 3] / 255.0
    alpha_fore = (foreground[:, :, 3] / 255.0) * alpha

    for c in range(3):
        background[:, :, c] = np.ubyte(
            alpha_fore * foreground[:, :, c]
            + alpha_back * background[:, :, c] * (1 - alpha_fore)
        )

    background[:, :, 3] = np.ubyte((1 - (1 - alpha_fore) * (1 - alpha_back)) * 255)

def cover(background: np.ndarray, foreground: np.ndarray, alpha: float = 1.0) -> None:
    """
    Cover foreground image onto background image, modifying background inplace.
    
    Reference: https://stackoverflow.com/a/71701023
    
    Args:
        background: RGBA background image (modified inplace)
        foreground: RGBA foreground image
        alpha: Alpha blending factor (0.0 to 1.0)
    """
    assert (
        background.shape == foreground.shape
    ), f"background and foreground should have the same shape. found: {background.shape} and {foreground.shape}"
    
    channels = background.shape[2]
    assert (
        channels == 4
    ), f"image should have exactly 4 channels (RGBA). found: {channels}"

    foreground_colors = foreground[:, :, :3]
    alpha_channel = foreground[:, :, 3] / 255.0  # 0-255 => 0.0-1.0
    alpha_channel = alpha_channel * alpha
    alpha_mask = np.dstack((alpha_channel, alpha_channel, alpha_channel))

    # Combine the background with the overlay image weighted by alpha
    background[:, :, :3] = (
        background[:, :, :3] * (1 - alpha_mask) + foreground_colors * alpha_mask
    )

def intersectRect(rect1: list[int], rect2: list[int]) -> list[int]:
    """
    Intersect two rectangles and return the intersected rectangle.

    Args:
        rect1: [left, top, width, height]
        rect2: [left, top, width, height]

    Returns:
        Intersected rectangle: [left, top, width, height]
    """
    l1, t1, w1, h1 = rect1
    r1, b1 = l1 + w1, t1 + h1
    l2, t2, w2, h2 = rect2
    r2, b2 = l2 + w2, t2 + h2

    l, r = max(l1, l2), min(r1, r2)
    t, b = max(t1, t2), min(b1, b2)

    return [l, t, max(0, r - l), max(0, b - t)]

def putText2(
    image: np.ndarray,
    text: str,
    center: list[int],
    font_face: int = 0,
    font_scale: float = 1.0,
    color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 1,
) -> None:
    """
    Put centered multi-line text on image, modifying image inplace.

    Args:
        image: Image to draw text on (modified inplace)
        text: Text to draw (can contain newlines)
        center: [x, y] center position for text
        font_face: OpenCV font face constant
        font_scale: Font scale factor
        color: RGB color tuple
        thickness: Text thickness
    """
    INNER_LINE_MARGIN = 5
    x, y = center
    lines = text.splitlines()

    sizes = [
        cv2.getTextSize(line, font_face, font_scale, thickness)[0] for line in lines
    ]

    h_sum = sum(size[1] for size in sizes) + (len(sizes) - 1) * INNER_LINE_MARGIN
    y_base = y - h_sum // 2

    for i, (w, h) in enumerate(sizes):
        cv2.putText(
            image,
            lines[i],
            (x - w // 2, y_base),
            font_face,
            font_scale,
            color,
            thickness,
        )
        y_base += h + INNER_LINE_MARGIN

def putInverseColorText(
    image: np.ndarray,
    text: str,
    pos: list[int],
    font_face: int = 0,
    font_scale: float = 1.0,
    thickness: int = 1,
    putTextFunc: Callable = putText2,
) -> None:
    """
    Put text on image with inverse color, modifying image inplace.
    
    The text color will be inverted relative to the background for better visibility.

    Args:
        image: Image to draw text on (modified inplace)
        text: Text to draw
        pos: [x, y] position for text
        font_face: OpenCV font face constant
        font_scale: Font scale factor
        thickness: Text thickness
        putTextFunc: Function to use for placing text
    """
    mask = np.zeros((*image.shape[:2], 3), dtype=np.uint8)
    putTextFunc(mask, text, pos, font_face, font_scale, (255, 255, 255), thickness)

    # Invert colors: white mask becomes black text, black mask becomes white text
    image[:, :, :3] = mask + (2 * (0.5 - mask / 255.0)) * image[:, :, :3]