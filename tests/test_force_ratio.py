"""Unit tests for the forced-aspect-ratio radio on Krea 2: crop is a centre crop, extend
outpaints the missing bands through the AnyPaint LoRA (faked here: no GPU).

Run:  .venv/Scripts/python tests/test_force_ratio.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image  # noqa: E402

import cz_pipeline as czp  # noqa: E402


def test_crop_still_crops():
    out = czp._crop_to_ratio(Image.new("RGB", (512, 768)), 16, 9)
    assert out.size[0] == 512 and out.size[1] < 768
    assert abs(out.size[0] / out.size[1] - 16 / 9) < 0.02


def test_mode_setter_normalises():
    old = czp.FORCE_RATIO_MODE
    try:
        czp.set_force_ratio_mode("EXTEND")
        assert czp.FORCE_RATIO_MODE == "extend"
        czp.set_force_ratio_mode("anything at all")
        assert czp.FORCE_RATIO_MODE == "crop"
    finally:
        czp.FORCE_RATIO_MODE = old


def test_extend_outpaints_to_the_ratio():
    # The bands are painted by _anypaint_fill (the AnyPaint LoRA): faked, so that what
    # is checked is the geometry -- the result reaches the ratio and the source survives.
    seen = []

    def fill(image, mask, prompt, steps, strength, seed, label="Inpainting"):
        assert image.size == mask.size and mask.getbbox() is not None
        seen.append(image.size)
        return Image.new("RGB", image.size, (0, 0, 255))

    old = czp._anypaint_fill
    czp._anypaint_fill = fill
    try:
        out = czp._extend_to_ratio(Image.new("RGB", (512, 768), (255, 0, 0)), 16, 9, "", 6, 1)
    finally:
        czp._anypaint_fill = old
    assert seen, "extend must go through the AnyPaint fill"
    assert abs(out.size[0] / out.size[1] - 16 / 9) < 0.08, out.size
    cx, cy = out.size[0] // 2, out.size[1] // 2
    r, g, b = out.getpixel((cx, cy))
    assert r > 200 and b < 60, "the source must be kept in the centre"
    r, g, b = out.getpixel((4, cy))
    assert b > 200 and r < 60, "the added band must come from the fill"


def test_ui_radio_mapping():
    import cz_ui
    old_r, old_m = czp.FORCE_RATIO, czp.FORCE_RATIO_MODE
    try:
        cz_ui._ui_set_force_ratio("Crop to fit", "1152 x 896  (9:7)")
        assert czp.FORCE_RATIO and czp.FORCE_RATIO_MODE == "crop"
        cz_ui._ui_set_force_ratio("Off", "1152 x 896  (9:7)")
        assert czp.FORCE_RATIO == ""
    finally:
        czp.FORCE_RATIO, czp.FORCE_RATIO_MODE = old_r, old_m


if __name__ == "__main__":
    for fn in (test_crop_still_crops, test_mode_setter_normalises,
               test_extend_outpaints_to_the_ratio, test_ui_radio_mapping):
        fn()
        print(f"OK {fn.__name__}")
    print("All force-ratio tests passed.")
