"""The AnyPaint inpaint conditioning (cz_krea2_anypaint) and the crop/work-size helpers
of cz_pipeline, WITHOUT the 26 GB model.

What is checked here is what fails silently on the real model: a mask read the wrong way
round, a reference placed on the wrong coordinates, an attention processor that is not
the stock computation, kept pixels that drift. A tiny randomly-initialised
Krea2Transformer2DModel stands in for the real one.
"""
import os
import sys
import types

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cz_krea2_anypaint as A  # noqa: E402
import cz_krea2_edit as E  # noqa: E402


def _canvas(w=256, h=192, color=(200, 40, 40)):
    return Image.new("RGB", (w, h), color)


def _mask(w=256, h=192, box=(96, 64, 160, 128)):
    m = Image.new("L", (w, h), 0)
    m.paste(255, box)
    return m


# --- prepare ------------------------------------------------------------------------

def test_prepare_flattens_painted_area_to_the_median_of_what_is_kept():
    img = _canvas()
    img.paste((0, 255, 0), (96, 64, 160, 128))        # what the mask covers
    p = A.prepare(img, _mask())
    assert p.canvas_size == (256, 192)
    assert p.condition.size == (256, 192)              # already <= 384: not enlarged
    assert p.condition.getpixel((128, 96)) == (200, 40, 40)   # green is gone
    assert p.known_image.getpixel((128, 96)) == (0, 255, 0)   # the source is untouched


def test_prepare_reference_is_capped_at_384_on_the_16_grid():
    p = A.prepare(_canvas(1024, 768), _mask(1024, 768, (100, 100, 300, 300)))
    assert p.condition.size == (384, 288)
    assert all(s % 16 == 0 for s in p.condition.size)


def test_prepare_keep_mask_leaves_a_seam_around_the_painted_area():
    p = A.prepare(_canvas(), _mask(), seam_px=32)
    keep = np.asarray(p.keep_mask) > 127
    assert not keep[96, 128]            # painted
    assert not keep[96, 96 - 30]        # inside the 32 px seam: free
    assert keep[96, 96 - 40]            # beyond it: restored
    assert keep[0, 0]


def test_prepare_mask_is_binary_at_127():
    m = Image.new("L", (256, 192), 100)                # grey below the threshold = keep
    m.paste(200, (96, 64, 160, 128))                   # grey above = paint
    paint = np.asarray(A.prepare(_canvas(), m).paint_mask)
    assert set(np.unique(paint)) == {0, 255}
    assert paint[96, 128] == 255 and paint[0, 0] == 0


@pytest.mark.parametrize("image, mask, needle", [
    (_canvas(250, 192), _mask(250, 192), "multiple of 16"),
    (_canvas(), _mask(128, 96, (10, 10, 20, 20)), "must match"),
    (_canvas(), Image.new("L", (256, 192), 0), "nothing to paint"),
])
def test_prepare_refuses_bad_input(image, mask, needle):
    with pytest.raises(ValueError, match=needle):
        A.prepare(image, mask)


# --- token mask, reference coordinates, strength --------------------------------------

def test_one_painted_pixel_frees_its_whole_token():
    keep = Image.new("L", (64, 32), 255)
    keep.putpixel((17, 1), 0)                          # token (row 0, col 1)
    tokens = A._keep_tokens(keep, (2, 4), "cpu").reshape(2, 4)
    assert tokens.tolist() == [[True, False, True, True], [True, True, True, True]]


def test_reference_sits_on_frame_1_stretched_over_the_target():
    ids = A._reference_ids((2, 2), (8, 4), "cpu").reshape(2, 2, 3)
    assert (ids[..., 0] == 1).all()
    # cell centres on cell centres: a 2-row reference over 8 rows -> rows 1.5 and 5.5
    assert ids[:, 0, 1].tolist() == [1.5, 5.5]
    assert ids[0, :, 2].tolist() == [0.5, 2.5]
    # same grid: the reference coincides with the target's own integer coordinates
    same = A._reference_ids((3, 5), (3, 5), "cpu").reshape(3, 5, 3)
    assert same[2, 4].tolist() == [1.0, 2.0, 4.0]


@pytest.mark.parametrize("steps, strength, expected", [
    (8, 1.0, 0), (8, 0.85, 1), (8, 0.5, 4), (8, 0.0, 7), (8, 5.0, 0), (1, 0.3, 0),
])
def test_start_index(steps, strength, expected):
    assert A.start_index(steps, strength) == expected


# --- the attention processor, on a tiny real transformer ------------------------------

TEXT_LAYERS, TEXT_DIM = 2, 32


@pytest.fixture(scope="module")
def tiny():
    from diffusers.models.transformers.transformer_krea2 import Krea2Transformer2DModel
    torch.manual_seed(0)
    model = Krea2Transformer2DModel(
        in_channels=64, num_layers=2, attention_head_dim=16, num_attention_heads=4,
        num_key_value_heads=2, intermediate_size=64, timestep_embed_dim=32,
        text_hidden_dim=TEXT_DIM, num_text_layers=TEXT_LAYERS, text_num_attention_heads=2,
        text_num_key_value_heads=2, text_intermediate_size=64, num_layerwise_text_blocks=1,
        num_refiner_text_blocks=1, axes_dims_rope=(4, 6, 6))
    # Fresh weights can zero an output projection: randomise so a difference shows.
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn_like(p) * 0.05)
    return model.eval()


def _text(batch=1, length=5):
    return torch.randn(batch, length, TEXT_LAYERS, TEXT_DIM)


def _forward(model, hidden, text, grid, mask=None):
    ids = torch.cat([torch.zeros(text.shape[1], 3), E._grid_ids(0, *grid)])
    with torch.no_grad():
        return model(hidden_states=hidden, encoder_hidden_states=text,
                     timestep=torch.full((hidden.shape[0],), 0.5), position_ids=ids,
                     encoder_attention_mask=mask, return_dict=False)[0]


def _plain(model):
    return [A.Krea2KVAttnProcessor() for _ in model.transformer_blocks]


def test_processor_without_hooks_is_the_stock_attention(tiny):
    torch.manual_seed(1)
    hidden, text = torch.randn(1, 12, 64), _text()
    mask = torch.tensor([[True, True, True, False, False]])
    for m in (None, mask):
        stock = _forward(tiny, hidden, text, (3, 4), m)
        with A._block_processors(tiny, _plain(tiny)):
            ours = _forward(tiny, hidden, text, (3, 4), m)
        assert torch.allclose(stock, ours, atol=1e-5), float((stock - ours).abs().max())


def test_processors_are_put_back_even_on_error(tiny):
    before = [b.attn.processor for b in tiny.transformer_blocks]
    with pytest.raises(RuntimeError):
        with A._block_processors(tiny, _plain(tiny)):
            raise RuntimeError("boom")
    assert [b.attn.processor for b in tiny.transformer_blocks] == before
    with pytest.raises(ValueError):
        A._block_processors(tiny, [A.Krea2KVAttnProcessor()])


def test_reference_kv_is_one_pair_per_block_and_conditions_the_output(tiny):
    torch.manual_seed(2)
    pipe = types.SimpleNamespace(transformer=tiny)
    ref = torch.randn(1, 6, 64)
    kv = A._precompute_ref_kv(pipe, ref, A._reference_ids((2, 3), (3, 4), "cpu"))
    assert len(kv) == len(tiny.transformer_blocks)
    for key, value in kv:                              # (batch, kv heads, tokens, head dim)
        assert key.shape == value.shape == (1, 2, 6, 16)
    assert not isinstance(tiny.transformer_blocks[0].attn.processor, A.Krea2KVAttnProcessor)

    hidden, text = torch.randn(1, 12, 64), _text()
    mask = torch.tensor([[True, True, True, True, False]])
    stock = _forward(tiny, hidden, text, (3, 4), mask)
    with A._block_processors(tiny, [A.Krea2KVAttnProcessor(cache=p) for p in kv]):
        cached = _forward(tiny, hidden, text, (3, 4), mask)   # mask extended, no crash
    assert cached.shape == stock.shape
    assert not torch.allclose(stock, cached, atol=1e-4)

    other = A._precompute_ref_kv(pipe, ref + 1.0, A._reference_ids((2, 3), (3, 4), "cpu"))
    with A._block_processors(tiny, [A.Krea2KVAttnProcessor(cache=p) for p in other]):
        changed = _forward(tiny, hidden, text, (3, 4), mask)
    assert not torch.allclose(cached, changed, atol=1e-4)


# --- the sampling loop, with the encoders faked ----------------------------------------

def _fake_pipe(model, calls):
    from diffusers import FlowMatchEulerDiscreteScheduler

    class Pipe:
        transformer = model
        patch_size = 2
        scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True)
        config = types.SimpleNamespace(is_distilled=True)
        _execution_device = torch.device("cpu")
        interrupt = False

        @property
        def guidance_scale(self):
            return self._guidance_scale

        @property
        def do_classifier_free_guidance(self):
            return self._guidance_scale > 0

        def prepare_latents(self, batch, channels, height, width, dtype, device, generator, _):
            return torch.randn(batch, (height // 16) * (width // 16), 64,
                               generator=generator, dtype=dtype)

    return Pipe()


@pytest.fixture
def faked(monkeypatch, tiny):
    calls = {"labels": [], "forwards": 0}

    def grounded_embeds(pipe, prompt, images, grounding_px=768, system_prompt="",
                        picture_labels=False):
        calls["labels"].append(picture_labels)
        return _text(1, 4), torch.ones(1, 4, dtype=torch.bool)

    def pack(pipe, pixels):                            # 16 px cells, 3 -> 64 channels
        gh, gw = pixels.shape[-2] // 16, pixels.shape[-1] // 16
        cells = F.adaptive_avg_pool2d(pixels, (gh, gw)).flatten(2).transpose(1, 2)
        return cells.repeat(1, 1, 22)[..., :64], (gh, gw)

    monkeypatch.setattr(E, "grounded_embeds", grounded_embeds)
    monkeypatch.setattr(E, "_vae_encode", lambda pipe, pixels: pixels)
    monkeypatch.setattr(E, "_pack", pack)
    monkeypatch.setattr(E, "_decode", lambda pipe, latents, h, w: latents)
    real = tiny.forward

    def counting(*a, **k):
        calls["forwards"] += 1
        return real(*a, **k)

    monkeypatch.setattr(tiny, "forward", counting)
    return _fake_pipe(tiny, calls), calls


def _run(pipe, strength=1.0, guidance=0.0, steps=4):
    img = _canvas(128, 96)
    prepared = A.prepare(img, _mask(128, 96, (48, 32, 80, 64)), seam_px=16)
    ticks = []
    out = A.generate(pipe, prepared, "a cat", steps, torch.Generator().manual_seed(3),
                     guidance_scale=guidance, strength=strength,
                     callback=lambda i, n: ticks.append((i, n)))
    known, grid = E._pack(pipe, A._pixels(img))
    keep = A._keep_tokens(prepared.keep_mask, grid, "cpu")
    return out, known, keep, ticks


def test_kept_tokens_come_back_as_the_source_and_the_rest_is_painted(faked):
    pipe, calls = faked
    out, known, keep, ticks = _run(pipe)
    assert 0 < int(keep.sum()) < keep.numel()
    k = keep.expand_as(out)
    assert torch.allclose(out[k], known[k], atol=1e-5)          # sigma 0: the source itself
    assert not torch.allclose(out[~k], known[~k], atol=1e-3)    # the painted area moved
    assert ticks == [(0, 4), (1, 4), (2, 4), (3, 4)]
    assert calls["forwards"] == 4 and calls["labels"] == [True]
    assert not isinstance(pipe.transformer.transformer_blocks[0].attn.processor,
                          A.Krea2KVAttnProcessor)


def test_strength_skips_leading_steps_and_cfg_doubles_the_passes(faked):
    pipe, calls = faked
    _out, _known, _keep, ticks = _run(pipe, strength=0.5)
    assert ticks == [(0, 2), (1, 2)] and calls["forwards"] == 2
    calls["forwards"] = 0
    _run(pipe, guidance=2.0)
    assert calls["forwards"] == 8 and calls["labels"][-2:] == [True, True]


def test_a_sampler_without_one_sigma_per_step_is_refused(faked):
    pipe, _calls = faked
    import functools
    real = pipe.scheduler.set_timesteps

    @functools.wraps(real)                             # keeps the `sigmas` parameter visible
    def set_timesteps(*a, **k):
        real(*a, **k)
        pipe.scheduler.sigmas = pipe.scheduler.sigmas[:-1]

    pipe.scheduler.set_timesteps = set_timesteps
    try:
        with pytest.raises(RuntimeError, match="Euler"):
            _run(pipe)
    finally:
        del pipe.scheduler.set_timesteps


# --- cz_pipeline: the crop the diffusion works on -------------------------------------

def test_crop_box_is_the_mask_plus_context_and_whole_image_when_large():
    import cz_pipeline as czp
    m = Image.new("L", (2000, 1500), 0)
    m.paste(255, (900, 700, 1100, 800))                # 200 x 100 -> pad 100
    assert czp._inpaint_crop_box(m, m.size) == (800, 600, 1200, 900)
    m.paste(255, (10, 10, 60, 40))                     # near a corner: clamped, no negative
    x0, y0, _x1, _y1 = czp._inpaint_crop_box(m, m.size)
    assert (x0, y0) == (0, 0)
    big = Image.new("L", (1000, 1000), 0)
    big.paste(255, (100, 100, 800, 800))
    assert czp._inpaint_crop_box(big, big.size) == (0, 0, 1000, 1000)
    assert czp._inpaint_crop_box(Image.new("L", (640, 480), 0), (640, 480)) == (0, 0, 640, 480)


def test_small_crops_are_enlarged_for_the_diffusion():
    import cz_pipeline as czp
    img, m = Image.new("RGB", (400, 300)), Image.new("L", (400, 300), 255)
    work, work_mask, back = czp._inpaint_work_res(img, m)
    assert back == (400, 300) and work.size == work_mask.size
    assert work.size[0] * work.size[1] >= 0.9 * czp.INPAINT_MIN_PX
    assert all(s % 32 == 0 for s in work.size)
    assert abs(work.size[0] / work.size[1] - 4 / 3) < 0.06


def test_inpaint_run_pastes_only_the_crop_back(monkeypatch):
    import cz_pipeline as czp
    seen = {}

    def fill(image, mask, prompt, steps, strength, seed, label="Inpainting"):
        seen.update(size=image.size, mask=mask.size, strength=strength)
        return Image.new("RGB", image.size, (0, 0, 255))

    monkeypatch.setattr(czp, "_anypaint_fill", fill)
    src = Image.new("RGB", (2000, 1500), (255, 255, 255))
    m = Image.new("L", (2000, 1500), 0)
    m.paste(255, (900, 700, 1100, 800))
    out = czp.inpaint_run(src, m, "blue", 8, 0.9, 1)
    assert out.size == src.size and seen["size"] == seen["mask"]
    assert seen["size"][0] % 16 == 0 and seen["size"][1] % 16 == 0
    assert seen["strength"] == 0.9
    assert out.getpixel((1000, 750)) == (0, 0, 255)            # painted
    assert out.getpixel((850, 650)) == (255, 255, 255)         # in the crop, outside the mask
    assert out.getpixel((10, 10)) == (255, 255, 255)           # outside the crop


def test_join_sits_in_the_middle_of_the_redrawn_band():
    """The original <-> generated blend is centred half a seam OUTSIDE the painted area
    and is over before the band ends (beyond it both images are the same anyway)."""
    import cz_pipeline as czp
    m = Image.new("L", (400, 100), 0)
    m.paste(255, (0, 0, 200, 100))                     # painted: x < 200
    j = czp._join_mask(m, feather=6, seam_px=32)
    row = np.asarray(j)[50]
    assert row[190] == 255 and row[200] > 240          # the painted edge is fully generated
    assert 90 < row[216] < 165                         # mid-band: the 50/50 point
    assert row[234] < 8                                # the band's outer edge: the original
    assert np.array_equal(np.asarray(czp._join_mask(m, 0, 32)), np.asarray(m))
