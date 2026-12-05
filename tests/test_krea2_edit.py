"""Geometry and guard rails of the Krea 2 edit conditioning (cz_krea2_edit).

These run WITHOUT the 26 GB model: the source geometry, the RoPE coordinates and the
refusals are pure functions. They are the parts where a silent mistake is expensive --
train/infer geometry has to match to the pixel, and a reference placed on the wrong frame
is simply ignored by the LoRA with no error anywhere.
"""
import os
import sys

import pytest
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cz_krea2_edit as E  # noqa: E402


def _img(w, h):
    return Image.new("RGB", (w, h), (128, 64, 32))


# --- source geometry ---------------------------------------------------------------

def test_fit_matched_ar_fills_target_exactly():
    """Matched AR must land on the target grid exactly: a 1-2 token margin makes the
    target's edge columns repeat adjacent reference content."""
    out = E._fit_source(_img(2048, 2048), 1024, 1024, "fit")
    assert out.shape[-2:] == (1024, 1024)


def test_fit_near_matched_ar_still_fills_exactly():
    """Within CROP_TOL (8 %) a minimal centre crop is preferred over a margin."""
    out = E._fit_source(_img(1000, 1024), 1024, 1024, "fit")
    assert out.shape[-2:] == (1024, 1024)


def test_fit_genuine_ar_mismatch_snaps_to_16():
    """A real mismatch keeps the AR and snaps to the /16 grid (the trainer's arithmetic):
    anything else shifts the centred offset and shows up as a band seam."""
    out = E._fit_source(_img(512, 1536), 1024, 1024, "fit")
    h, w = out.shape[-2:]
    assert h % 16 == 0 and w % 16 == 0, (h, w)
    assert h <= 1024 and w <= 1024
    # AR preserved within one /16 step
    assert abs((w / h) - (512 / 1536)) < 0.05


def test_crop_mode_always_fills_target():
    out = E._fit_source(_img(512, 1536), 1024, 768, "crop")
    assert out.shape[-2:] == (1024, 768)


def test_fit_output_is_unit_range_rgb():
    out = E._fit_source(_img(300, 400), 512, 512, "fit")
    assert out.shape[:2] == (1, 3)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


# --- RoPE coordinates --------------------------------------------------------------

def test_grid_ids_frame_and_stride():
    ids = E._grid_ids(1, 4, 6)
    assert ids.shape == (24, 3)
    assert torch.all(ids[:, 0] == 1), "the reference must sit on its own frame"
    # stride 1 on both axes
    assert ids[:, 1].unique().tolist() == [0.0, 1.0, 2.0, 3.0]
    assert ids[:, 2].unique().tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]


def test_grid_ids_fractional_centre_offset():
    """RoPE is continuous: an odd gap centres on a half token, and rounding it put
    references 8px off their true centre."""
    ids = E._grid_ids(1, 3, 3, off_h=0.5, off_w=0.5)
    assert ids[:, 1].min() == pytest.approx(0.5)
    assert ids[:, 2].min() == pytest.approx(0.5)


def test_target_sits_on_frame_zero():
    assert torch.all(E._grid_ids(0, 8, 8)[:, 0] == 0)


def test_place_aligned_is_identity():
    ids = E._grid_ids(1, 4, 4)
    out, x0 = E._place(ids, "aligned", 4, 4, 4.0)
    assert torch.equal(out, ids) and x0 == 4.0


def test_place_beside_leaves_no_overlap_with_target():
    th = tw = 8
    ids = E._grid_ids(1, 4, 4)
    out, nxt = E._place(ids, "beside", th, tw, float(tw))
    assert float(out[:, 2].min()) >= tw, "beside must clear the target canvas"
    assert nxt > float(out[:, 2].max() - 1)
    # the reference's own internal layout is unchanged
    assert len(out[:, 2].unique()) == 4


def test_place_beside_stacks_two_refs_without_overlap():
    th = tw = 8
    a, x0 = E._place(E._grid_ids(1, 4, 4), "beside", th, tw, float(tw))
    b, _ = E._place(E._grid_ids(2, 4, 4), "beside", th, tw, x0)
    assert float(b[:, 2].min()) > float(a[:, 2].max())


def test_place_bag_collapses_to_one_position():
    out, _ = E._place(E._grid_ids(1, 4, 4), "bag", 8, 8, 8.0)
    assert len(out[:, 1].unique()) == 1 and len(out[:, 2].unique()) == 1
    assert float(out[0, 1]) == pytest.approx(3.5)


def test_place_rejects_unknown_mode():
    with pytest.raises(ValueError, match="unknown ref position"):
        E._place(E._grid_ids(1, 2, 2), "sideways", 4, 4, 4.0)


# --- guard rails -------------------------------------------------------------------

def test_ref_boost_is_refused_not_ignored():
    """The fidelity dial needs an (L, L) attention bias diffusers will not take. Silently
    ignoring it would return an image the caller did not ask for."""
    with pytest.raises(NotImplementedError, match="ref_boost"):
        E.generate_edit(None, _img(64, 64), "x", 64, 64, 1, None, ref_boost=2.0)


def test_no_source_image_is_refused():
    with pytest.raises(ValueError, match="at least one source image"):
        E.generate_edit(None, [], "x", 64, 64, 1, None)


def test_more_than_two_references_refused():
    with pytest.raises(ValueError, match="At most two references"):
        E.generate_edit(None, [_img(64, 64)] * 3, "x", 64, 64, 1, None)


def test_bad_fit_mode_refused():
    with pytest.raises(ValueError, match="fit_mode"):
        E.generate_edit(None, _img(64, 64), "x", 64, 64, 1, None, fit_mode="squash")


def test_ref_positions_length_must_match():
    with pytest.raises(ValueError, match="ref_positions has"):
        E.generate_edit(None, [_img(64, 64)], "x", 64, 64, 1, None,
                        ref_positions=["aligned", "beside"])


# --- template ----------------------------------------------------------------------

def test_system_prefix_shape():
    p = E._system_prefix()
    assert p.startswith("<|im_start|>system\n") and p.endswith("<|im_start|>user\n")
    assert E.DEFAULT_SYSTEM in p


def test_system_prefix_override():
    p = E._system_prefix("  focus on facial identity  ")
    assert "focus on facial identity" in p and E.DEFAULT_SYSTEM not in p


def test_vision_block_opens_the_user_turn():
    """The image has to be read WITH the instruction: the vision block comes first in the
    user turn, exactly as the LoRAs were trained."""
    assert E.VISION_BLOCK == "<|vision_start|><|image_pad|><|vision_end|>"


# --- the sequence, end to end, against the REAL diffusers classes ----------------------
# A miniature Krea2Pipeline (random weights, CPU, a few MB): everything in generate_edit()
# runs for real EXCEPT the Qwen3-VL forward, which is stubbed -- that one can only be
# checked with the actual 9 GB encoder. What this pins down is the part the LoRA depends
# on and that fails SILENTLY when wrong: which frame each token sits on, that the
# references stay clean and constant, and that only the target slice is stepped.

TEXT_DIM, TEXT_SEQ = 32, 20


@pytest.fixture(scope="module")
def tiny_pipe():
    diffusers = pytest.importorskip("diffusers")
    if not hasattr(diffusers, "Krea2Pipeline"):
        pytest.skip("this diffusers build has no Krea 2 pipeline")
    from diffusers import (AutoencoderKLQwenImage, FlowMatchEulerDiscreteScheduler,
                           Krea2Pipeline, Krea2Transformer2DModel)
    torch.manual_seed(0)
    transformer = Krea2Transformer2DModel(
        in_channels=64, num_layers=2, attention_head_dim=16, num_attention_heads=4,
        num_key_value_heads=2, intermediate_size=128, timestep_embed_dim=32,
        text_hidden_dim=TEXT_DIM, num_text_layers=12, text_num_attention_heads=4,
        text_num_key_value_heads=4, text_intermediate_size=64,
        num_layerwise_text_blocks=1, num_refiner_text_blocks=1, axes_dims_rope=(4, 6, 6))
    vae = AutoencoderKLQwenImage(base_dim=8, z_dim=16, dim_mult=[1, 2, 4, 4],
                                 num_res_blocks=1, temperal_downsample=[False, True, True])
    scheduler = FlowMatchEulerDiscreteScheduler(   # Krea 2's own scheduler_config.json
        base_image_seq_len=256, base_shift=0.5, max_image_seq_len=6400, max_shift=1.15,
        num_train_timesteps=1000, shift=1.0, time_shift_type="exponential",
        use_dynamic_shifting=True)
    pipe = Krea2Pipeline(scheduler=scheduler, vae=vae, text_encoder=None, tokenizer=None,
                         transformer=transformer, is_distilled=True)
    return pipe.to("cpu")


class _Spy:
    """Records what reaches the transformer, and what the grounded encoder was asked."""

    def __init__(self, pipe, monkeypatch):
        self.calls, self.encodes = [], []
        real_forward = pipe.transformer.forward

        def forward(**kw):
            self.calls.append({k: (v.detach().clone() if torch.is_tensor(v) else v)
                               for k, v in kw.items()})
            return real_forward(**kw)

        def fake_embeds(_pipe, prompt, images, grounding_px=768, system_prompt="",
                        select_layers=None):
            self.encodes.append((prompt, [im.size for im in images], grounding_px))
            g = torch.Generator().manual_seed(len(prompt) + 7)
            return (torch.randn(1, TEXT_SEQ, 12, TEXT_DIM, generator=g),
                    torch.ones(1, TEXT_SEQ, dtype=torch.bool))

        monkeypatch.setattr(pipe.transformer, "forward", forward)
        monkeypatch.setattr(E, "grounded_embeds", fake_embeds)


def _run(pipe, images, w=96, h=128, steps=2, **kw):
    return E.generate_edit(pipe, images, "make the jacket red", w, h, steps,
                           torch.Generator().manual_seed(1), **kw)


def test_e2e_returns_an_image_of_the_requested_size(tiny_pipe, monkeypatch):
    _Spy(tiny_pipe, monkeypatch)
    out = _run(tiny_pipe, _img(96, 128))
    assert isinstance(out, Image.Image) and out.size == (96, 128)


def test_e2e_sequence_is_text_refs_target_on_the_right_frames(tiny_pipe, monkeypatch):
    spy = _Spy(tiny_pipe, monkeypatch)
    _run(tiny_pipe, _img(96, 128))           # same AR as the output: ref grid == target grid
    c = spy.calls[0]
    tgt = (128 // 16) * (96 // 16)            # 8 x 6 tokens
    assert c["hidden_states"].shape[1] == 2 * tgt, "one reference + the target"
    pos = c["position_ids"]
    assert pos.shape == (TEXT_SEQ + 2 * tgt, 3)
    assert torch.all(pos[:TEXT_SEQ] == 0), "text sits at the origin"
    assert torch.all(pos[TEXT_SEQ:TEXT_SEQ + tgt, 0] == 1), "the reference is on frame 1"
    assert torch.all(pos[TEXT_SEQ + tgt:, 0] == 0), "the target is on frame 0"
    # aligned: reference token (h, w) sits exactly on target token (h, w)
    assert torch.equal(pos[TEXT_SEQ:TEXT_SEQ + tgt, 1:], pos[TEXT_SEQ + tgt:, 1:])


def test_e2e_narrow_source_is_centred_not_stretched(tiny_pipe, monkeypatch):
    """A source narrower than the output keeps its AR and is centred on the target grid
    (here: a 4-token-wide reference inside a 6-token-wide target -> offset 1.0)."""
    spy = _Spy(tiny_pipe, monkeypatch)
    _run(tiny_pipe, _img(200, 400))
    c = spy.calls[0]
    tgt, ref = 8 * 6, 8 * 4
    assert c["hidden_states"].shape[1] == ref + tgt
    ref_pos = c["position_ids"][TEXT_SEQ:TEXT_SEQ + ref]
    assert float(ref_pos[:, 2].min()) == pytest.approx(1.0)
    assert float(ref_pos[:, 2].max()) == pytest.approx(4.0)
    assert float(ref_pos[:, 1].min()) == pytest.approx(0.0)


def test_e2e_references_stay_clean_and_only_the_target_moves(tiny_pipe, monkeypatch):
    spy = _Spy(tiny_pipe, monkeypatch)
    _run(tiny_pipe, _img(96, 128), steps=3)
    tgt = 8 * 6
    first, last = spy.calls[0]["hidden_states"], spy.calls[-1]["hidden_states"]
    assert len(spy.calls) == 3, "guidance 0 -> one transformer call per step"
    assert torch.equal(first[:, :tgt], last[:, :tgt]), "reference tokens must never be noised"
    assert not torch.equal(first[:, tgt:], last[:, tgt:]), "the target must be denoised"


def test_e2e_two_references_take_frames_one_and_two(tiny_pipe, monkeypatch):
    spy = _Spy(tiny_pipe, monkeypatch)
    _run(tiny_pipe, [_img(96, 128), _img(96, 128)], ref_positions=["aligned", "beside"])
    pos, tgt = spy.calls[0]["position_ids"], 8 * 6
    assert torch.all(pos[TEXT_SEQ:TEXT_SEQ + tgt, 0] == 1), "scene on frame 1"
    subject = pos[TEXT_SEQ + tgt:TEXT_SEQ + 2 * tgt]
    assert torch.all(subject[:, 0] == 2), "subject on frame 2"
    assert float(subject[:, 2].min()) >= 6, "'beside' clears the 6-token-wide canvas"
    assert spy.encodes[0][1] == [(96, 128), (96, 128)], "both images reach the encoder"


def test_e2e_cfg_grounds_the_negative_on_the_same_images(tiny_pipe, monkeypatch):
    """The trained unconditional is (empty prompt + the SAME image): a text-only negative
    is not what the LoRA saw."""
    spy = _Spy(tiny_pipe, monkeypatch)
    _run(tiny_pipe, _img(96, 128), steps=2, guidance_scale=3.0, negative_prompt="")
    assert [e[0] for e in spy.encodes] == ["make the jacket red", ""]
    assert spy.encodes[0][1] == spy.encodes[1][1], "the negative sees the same image"
    assert len(spy.calls) == 4, "two transformer calls per step under CFG"


def test_e2e_callback_reports_every_step(tiny_pipe, monkeypatch):
    _Spy(tiny_pipe, monkeypatch)
    seen = []
    _run(tiny_pipe, _img(96, 128), steps=3, callback=lambda i, n: seen.append((i, n)))
    assert seen == [(0, 3), (1, 3), (2, 3)]


# --- the cz_pipeline entry point ---------------------------------------------------

def test_entry_point_refuses_without_a_lora_before_loading_anything(monkeypatch):
    """No edit LoRA -> the reference tokens mean nothing and the source would be silently
    ignored. The refusal has to come BEFORE the 26 GB model is mounted."""
    import cz_pipeline as P
    monkeypatch.setattr(P, "LORAS", [])
    monkeypatch.setattr(P, "get_pipe", lambda *a, **k: pytest.fail("the model was loaded"))
    with pytest.raises(P.UnsupportedFeature, match="edit LoRA"):
        P.generate_edit(_img(64, 64), "x", 64, 64, 1, seed=1)


def test_entry_point_hands_its_settings_to_the_edit_module(monkeypatch):
    """The signature cz_pipeline calls must be the one cz_krea2_edit exposes."""
    import inspect

    import cz_pipeline as P
    accepted = set(inspect.signature(E.generate_edit).parameters)   # the REAL one
    got = {}

    def fake(pipe, images, prompt, w, h, steps, generator, **kw):
        got.update(kw, images=images, prompt=prompt, size=(w, h), steps=steps)
        return _img(w, h)

    monkeypatch.setattr(P, "LORAS", [("krea2_identity_edit_v2.safetensors", 1.0)])
    monkeypatch.setattr(P, "_APPLIED_LORAS", [("krea2_identity_edit_v2.safetensors", 1.0)])
    monkeypatch.setattr(P, "get_pipe", lambda *a, **k: object())
    monkeypatch.setattr(P, "_set_slicing", lambda *a, **k: None)
    monkeypatch.setattr(E, "generate_edit", fake)
    out = P.generate_edit(_img(64, 64), "restage", 1000, 1024, 8, seed=3,
                          ref_positions="beside", grounding_px=512)
    assert out.size == got["size"] == (P.round_to_multiple(1000), 1024)
    assert got["prompt"] == "restage" and got["steps"] == 8 and len(got["images"]) == 1
    assert got["ref_positions"] == "beside" and got["grounding_px"] == 512
    assert got["fit_mode"] == P.EDIT_FIT_MODE and got["ref_boost"] == 1.0
    # every keyword cz_pipeline passes is one generate_edit really accepts
    assert set(got) - {"images", "prompt", "size", "steps"} <= accepted


def test_entry_point_works_in_a_fresh_process(monkeypatch):
    """set_loras() only records the REQUEST; the adapters land when the pipe is mounted.
    The guard used to test the applied set BEFORE the load, so the documented
    `set_loras(); generate_edit()` was refused on its very first run."""
    import cz_pipeline as P
    lora = [("krea2_identity_edit_v2.safetensors", 1.0)]
    monkeypatch.setattr(P, "LORAS", list(lora))
    monkeypatch.setattr(P, "_APPLIED_LORAS", [])                 # nothing mounted yet

    def mount(*a, **k):
        monkeypatch.setattr(P, "_APPLIED_LORAS", list(lora))     # what _ensure_base does
        return object()

    monkeypatch.setattr(P, "get_pipe", mount)
    monkeypatch.setattr(P, "_set_slicing", lambda *a, **k: None)
    monkeypatch.setattr(E, "generate_edit", lambda pipe, images, prompt, w, h, *a, **k: _img(w, h))
    assert P.generate_edit(_img(64, 64), "x", 64, 64, 1, seed=1).size == (64, 64)


def test_entry_point_refuses_when_the_lora_did_not_apply(monkeypatch):
    """Requested but not applied (missing file, unsupported format): the model would run
    without it and ignore the source, so the render is refused rather than returned."""
    import cz_pipeline as P
    monkeypatch.setattr(P, "LORAS", [("krea2_identity_edit_v2.safetensors", 1.0)])
    monkeypatch.setattr(P, "_APPLIED_LORAS", [])
    monkeypatch.setattr(P, "_APPLIED_LOKRS", [])
    monkeypatch.setattr(P, "get_pipe", lambda *a, **k: object())
    monkeypatch.setattr(E, "generate_edit", lambda *a, **k: pytest.fail("rendered without the LoRA"))
    with pytest.raises(P.UnsupportedFeature, match="could not be applied"):
        P.generate_edit(_img(64, 64), "x", 64, 64, 1, seed=1)


# --- the memory-efficient attention -------------------------------------------------

def test_edit_attention_matches_the_stock_processor(tiny_pipe):
    """Expanding the key/value heads by hand must be the SAME computation as enable_gqa:
    it only exists to keep SDPA off its math path (a full (heads, L, L) matrix, which a
    reference turns into an OOM)."""
    tr = tiny_pipe.transformer
    torch.manual_seed(3)
    kw = dict(hidden_states=torch.randn(1, 24, 64),
              encoder_hidden_states=torch.randn(1, TEXT_SEQ, 12, TEXT_DIM),
              timestep=torch.tensor([0.5]),
              position_ids=torch.cat([torch.zeros(TEXT_SEQ, 3), E._grid_ids(0, 4, 6)]),
              encoder_attention_mask=None, return_dict=False)
    with torch.no_grad():
        ref = tr(**kw)[0]
        with E._edit_attention(tr) as ctx:
            assert ctx.saved, "the tiny model uses grouped-query attention too"
            got = tr(**kw)[0]
    assert torch.allclose(ref, got, atol=1e-5), float((ref - got).abs().max())


def test_edit_attention_is_always_restored(tiny_pipe):
    tr = tiny_pipe.transformer
    before = [m.processor for m in tr.modules() if type(m).__name__ == "Krea2Attention"]
    with pytest.raises(RuntimeError):
        with E._edit_attention(tr):
            raise RuntimeError("boom")
    after = [m.processor for m in tr.modules() if type(m).__name__ == "Krea2Attention"]
    assert all(a is b for a, b in zip(before, after))


def test_denoise_tracks_no_gradient(tiny_pipe, monkeypatch):
    """Krea2Pipeline.__call__ is @torch.no_grad; our loop has to be too, or autograd keeps
    every activation of every step alive (62 GB at 832x1216)."""
    seen = []
    real = tiny_pipe.transformer.forward
    monkeypatch.setattr(tiny_pipe.transformer, "forward",
                        lambda **kw: (seen.append(torch.is_grad_enabled()), real(**kw))[1])
    monkeypatch.setattr(E, "grounded_embeds", lambda *a, **k: (
        torch.randn(1, TEXT_SEQ, 12, TEXT_DIM), None))
    _run(tiny_pipe, _img(96, 128))
    assert seen and not any(seen)


def test_cfg_negative_of_another_length_gets_its_own_coordinates(tiny_pipe, monkeypatch):
    """The grounded negative is a different prompt, so a different text length. Reusing the
    positive's position_ids crashed the first real CFG run (8295 vs 8315 tokens)."""
    calls = []
    real = tiny_pipe.transformer.forward
    monkeypatch.setattr(tiny_pipe.transformer, "forward",
                        lambda **kw: (calls.append(kw), real(**kw))[1])
    monkeypatch.setattr(E, "grounded_embeds", lambda pipe, prompt, *a, **k: (
        torch.randn(1, TEXT_SEQ if prompt else TEXT_SEQ - 5, 12, TEXT_DIM), None))
    _run(tiny_pipe, _img(96, 128), steps=1, guidance_scale=2.0)
    pos, neg = calls[0], calls[1]
    assert pos["position_ids"].shape[0] - neg["position_ids"].shape[0] == 5
    for c in (pos, neg):
        n = c["encoder_hidden_states"].shape[1]
        assert c["position_ids"].shape[0] == n + c["hidden_states"].shape[1]
        assert torch.all(c["position_ids"][:n] == 0)
