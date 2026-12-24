"""Unit tests for the Krea 2 single-file -> diffusers conversion (cz_pipeline).
Synthetic safetensors only (a few KB), no GPU, no model download.

Run:  .venv/Scripts/python tests/test_convert.py
"""
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402

import cz_pipeline as czp  # noqa: E402

TMP = tempfile.mkdtemp(prefix="cz_k2conv_")


# ------------------------------------------------------------- renommage ---

def test_rename_covers_every_rule():
    cases = {
        "first.weight": ("img_in.weight", None),
        "tmlp.0.bias": ("time_embed.linear_1.bias", None),
        "tproj.1.weight": ("time_mod_proj.weight", None),
        "txtmlp.0.scale": ("txt_in.norm.weight", None),
        "last.norm.scale": ("final_layer.norm.weight", None),
        "last.modulation.lin": ("final_layer.scale_shift_table", None),
        "txtfusion.projector.weight": ("text_fusion.projector.weight", None),
        "blocks.0.attn.wq.weight": ("transformer_blocks.0.attn.to_q.weight", None),
        "blocks.27.attn.wo.weight": ("transformer_blocks.27.attn.to_out.0.weight", None),
        "blocks.3.attn.gate.weight": ("transformer_blocks.3.attn.to_gate.weight", None),
        "blocks.5.attn.qknorm.knorm.scale": ("transformer_blocks.5.attn.norm_k.weight", None),
        "blocks.2.mlp.down.weight": ("transformer_blocks.2.ff.down.weight", None),
        "blocks.9.prenorm.scale": ("transformer_blocks.9.norm1.weight", None),
        "blocks.9.postnorm.scale": ("transformer_blocks.9.norm2.weight", None),
        "blocks.1.mod.lin": ("transformer_blocks.1.scale_shift_table", 6),
        "txtfusion.layerwise_blocks.0.attn.wv.weight":
            ("text_fusion.layerwise_blocks.0.attn.to_v.weight", None),
        "txtfusion.refiner_blocks.1.mlp.up.weight":
            ("text_fusion.refiner_blocks.1.ff.up.weight", None),
    }
    for src, want in cases.items():
        assert czp._krea2_rename(src) == want, src
    # cles inconnues -> None (jamais un mauvais mapping silencieux)
    for bad in ("blocks.0.attn.unknown", "double_blocks.0.img_mod.lin",  # FLUX
                "cap_embedder.0.weight",                                  # Z-Image
                "random.key"):
        assert czp._krea2_rename(bad) is None, bad


# ------------------------------------------------------------- dequant ---

def _mini_expected():
    """Petit 'modele attendu' pour tester la conversion sans les 12.9B."""
    return ({"note": "test-config"}, {
        "img_in.weight": (4, 4),
        "transformer_blocks.0.attn.to_q.weight": (4, 4),
        "transformer_blocks.0.scale_shift_table": (6, 4),
    })


def _write_comfy(path, wq, extra=None, prefix=""):
    sd = {
        prefix + "first.weight": torch.randn(4, 4).to(torch.bfloat16),
        prefix + "blocks.0.attn.wq.weight": wq,
        prefix + "blocks.0.mod.lin": torch.randn(24).to(torch.bfloat16),
    }
    sd.update(extra or {})
    save_file(sd, path)
    return path


def _convert(path, monkey_expected=True):
    old = czp._expected_transformer_keys
    old_cache = czp.CONFIG.get("convert_cache")
    try:
        if monkey_expected:
            czp._expected_transformer_keys = _mini_expected
        czp.CONFIG["convert_cache"] = os.path.join(TMP, "cache")
        return czp._converted_folder(path)
    finally:
        czp._expected_transformer_keys = old
        czp.CONFIG["convert_cache"] = old_cache
        if old_cache is None:
            czp.CONFIG.pop("convert_cache", None)


def test_bf16_roundtrip_and_reshape():
    wq = torch.randn(4, 4).to(torch.bfloat16)
    p = _write_comfy(os.path.join(TMP, "bf16.safetensors"), wq)
    folder = _convert(p)
    from safetensors.torch import load_file
    out = load_file(os.path.join(folder, "transformer",
                                 "diffusion_pytorch_model.safetensors"))
    assert set(out) == {"img_in.weight", "transformer_blocks.0.attn.to_q.weight",
                        "transformer_blocks.0.scale_shift_table"}
    assert torch.equal(out["transformer_blocks.0.attn.to_q.weight"], wq)
    assert out["transformer_blocks.0.scale_shift_table"].shape == (6, 4)
    assert json.load(open(os.path.join(folder, "transformer", "config.json")))[
        "note"] == "test-config"
    # cache: une 2e demande reutilise le dossier sans reconvertir
    assert _convert(p) == folder


def test_fp8_scaled_is_dequantized():
    w = torch.randn(4, 4)
    q = w.to(torch.float8_e4m3fn)
    scale = torch.tensor(2.5)
    p = os.path.join(TMP, "fp8.safetensors")
    _write_comfy(p, q, extra={"blocks.0.attn.wq.weight_scale": scale})
    folder = _convert(p)
    from safetensors.torch import load_file
    out = load_file(os.path.join(folder, "transformer",
                                 "diffusion_pytorch_model.safetensors"))
    got = out["transformer_blocks.0.attn.to_q.weight"].to(torch.float32)
    want = (q.to(torch.float32) * 2.5).to(torch.bfloat16).to(torch.float32)
    assert torch.allclose(got, want), "descale FP8 incorrect"


def test_int8_convrot_is_unrotated():
    out_f, in_f, g = 4, 16, 16
    w = torch.randn(out_f, in_f)
    H = czp._hadamard_ortho(g)
    w_rot = (w.view(out_f, -1, g) @ H.T).reshape(out_f, in_f)   # rotation aller
    scale = w_rot.abs().max() / 127.0
    q = torch.clamp(torch.round(w_rot / scale), -127, 127).to(torch.int8)
    blob = json.dumps({"convrot": True, "convrot_groupsize": g}).encode()
    p = os.path.join(TMP, "convrot.safetensors")
    _write_comfy(p, q, extra={
        "blocks.0.attn.wq.weight_scale": scale,
        "blocks.0.attn.wq.comfy_quant": torch.tensor(list(blob), dtype=torch.uint8),
    })
    # expected adapte a la shape 4x16
    def exp():
        return ({"note": "test-config"}, {
            "img_in.weight": (4, 4),
            "transformer_blocks.0.attn.to_q.weight": (out_f, in_f),
            "transformer_blocks.0.scale_shift_table": (6, 4),
        })
    old = czp._expected_transformer_keys
    old_cache = czp.CONFIG.get("convert_cache")
    try:
        czp._expected_transformer_keys = exp
        czp.CONFIG["convert_cache"] = os.path.join(TMP, "cache")
        folder = czp._converted_folder(p)
    finally:
        czp._expected_transformer_keys = old
        czp.CONFIG["convert_cache"] = old_cache
        if old_cache is None:
            czp.CONFIG.pop("convert_cache", None)
    from safetensors.torch import load_file
    got = load_file(os.path.join(folder, "transformer",
                                 "diffusion_pytorch_model.safetensors"))[
        "transformer_blocks.0.attn.to_q.weight"].to(torch.float32)
    corr = torch.corrcoef(torch.stack([got.flatten(), w.flatten()]))[0, 1]
    assert corr > 0.99, f"un-rotation ConvRot incorrecte (corr {corr:.3f})"


def test_aio_prefix_is_stripped():
    wq = torch.randn(4, 4).to(torch.bfloat16)
    p = os.path.join(TMP, "aio.safetensors")
    _write_comfy(p, wq, prefix="model.diffusion_model.",
                 extra={"text_encoders.qwen3.foo": torch.zeros(2)})
    folder = _convert(p)
    from safetensors.torch import load_file
    out = load_file(os.path.join(folder, "transformer",
                                 "diffusion_pytorch_model.safetensors"))
    assert "img_in.weight" in out and len(out) == 3


def test_foreign_architecture_is_refused():
    p = os.path.join(TMP, "flux.safetensors")
    save_file({"double_blocks.0.img_mod.lin.weight":
               torch.randn(4, 4).to(torch.bfloat16)}, p)
    try:
        _convert(p)
        raise AssertionError("expected RuntimeError for a non-Krea2 file")
    except RuntimeError as e:
        assert "not a Krea 2 checkpoint" in str(e)


def test_incomplete_file_reports_missing_keys():
    p = os.path.join(TMP, "incomplete.safetensors")
    save_file({"blocks.0.attn.wq.weight": torch.randn(4, 4).to(torch.bfloat16)}, p)
    try:
        _convert(p)
        raise AssertionError("expected RuntimeError for missing keys")
    except RuntimeError as e:
        assert "missing" in str(e)


def test_lora_and_svdquant_are_still_refused():
    p = os.path.join(TMP, "lora.safetensors")
    save_file({f"lora_unet_a{i}.lora_down.weight": torch.zeros(2, 2)
               for i in range(5)}, p)
    assert "LoRA" in (czp._safetensors_unsupported(p) or "")
    p2 = os.path.join(TMP, "svd.safetensors")
    save_file({"blocks.0.attn.wq.qweight": torch.zeros(2, 2, dtype=torch.int8),
               "txtfusion.projector.weight": torch.zeros(1, 12)}, p2)
    assert "SVDQuant" in (czp._safetensors_unsupported(p2) or "")
    # un FP8 'scaled' n'est PLUS refuse (il passe par la conversion)
    p3 = os.path.join(TMP, "fp8ok.safetensors")
    save_file({"blocks.0.attn.wq.weight": torch.zeros(2, 2).to(torch.float8_e4m3fn),
               "blocks.0.attn.wq.weight_scale": torch.tensor(1.0)}, p3)
    assert czp._safetensors_unsupported(p3) is None


def test_convert_cache_off_is_refused_clearly():
    old = czp.CONFIG.get("convert_cache")
    try:
        czp.CONFIG["convert_cache"] = "off"
        p = _write_comfy(os.path.join(TMP, "nocache.safetensors"),
                         torch.randn(4, 4).to(torch.bfloat16))
        try:
            czp._converted_folder(p)
            raise AssertionError("expected RuntimeError with convert_cache off")
        except RuntimeError as e:
            assert "convert_cache" in str(e)
    finally:
        czp.CONFIG["convert_cache"] = old
        if old is None:
            czp.CONFIG.pop("convert_cache", None)


def test_int8_convrot_declared_in_header_metadata():
    """Variante StableYogi: convrot declare dans __metadata__._quantization_metadata
    (pas de blobs par tenseur). L'ignorer = poids en bruit total."""
    out_f, in_f, g = 4, 16, 16
    w = torch.randn(out_f, in_f)
    H = czp._hadamard_ortho(g)
    w_rot = (w.view(out_f, -1, g) @ H.T).reshape(out_f, in_f)
    scale = w_rot.abs().max() / 127.0
    q = torch.clamp(torch.round(w_rot / scale), -127, 127).to(torch.int8)
    p = os.path.join(TMP, "convrot_meta.safetensors")
    meta = json.dumps({"format_version": "1.0", "layers": {
        "blocks.0.attn.wq": {"format": "int8_tensorwise", "convrot": True,
                             "convrot_groupsize": g}}})
    save_file({
        "first.weight": torch.randn(4, 4).to(torch.bfloat16),
        "blocks.0.attn.wq.weight": q,
        "blocks.0.attn.wq.weight_scale": scale,
        "blocks.0.mod.lin": torch.randn(24).to(torch.bfloat16),
    }, p, metadata={"_quantization_metadata": meta})

    def exp():
        return ({"note": "test-config"}, {
            "img_in.weight": (4, 4),
            "transformer_blocks.0.attn.to_q.weight": (out_f, in_f),
            "transformer_blocks.0.scale_shift_table": (6, 4),
        })
    old = czp._expected_transformer_keys
    old_cache = czp.CONFIG.get("convert_cache")
    try:
        czp._expected_transformer_keys = exp
        czp.CONFIG["convert_cache"] = os.path.join(TMP, "cache")
        folder = czp._converted_folder(p)
    finally:
        czp._expected_transformer_keys = old
        czp.CONFIG["convert_cache"] = old_cache
        if old_cache is None:
            czp.CONFIG.pop("convert_cache", None)
    from safetensors.torch import load_file
    got = load_file(os.path.join(folder, "transformer",
                                 "diffusion_pytorch_model.safetensors"))[
        "transformer_blocks.0.attn.to_q.weight"].to(torch.float32)
    corr = torch.corrcoef(torch.stack([got.flatten(), w.flatten()]))[0, 1]
    assert corr > 0.99, f"metadata-declared ConvRot not undone (corr {corr:.3f})"


def _write_gguf(path, arch, tensors):
    """GGUF synthetique: F32 direct, matrices 2D en Q8_0 reel."""
    import gguf
    import numpy as np
    w = gguf.GGUFWriter(path, arch)
    for name, arr in tensors.items():
        arr = arr.astype(np.float32)
        if arr.ndim == 2 and arr.shape[1] % 32 == 0:
            q = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
            w.add_tensor(name, q, raw_shape=q.shape,
                         raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            w.add_tensor(name, arr)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_gguf_krea2_reads_and_converts():
    import numpy as np
    wq = np.random.randn(4, 32).astype(np.float32)      # Q8_0 (32 = 1 bloc)
    first = np.random.randn(4, 4).astype(np.float32)    # F32
    mod = np.random.randn(24).astype(np.float32)
    p = _write_gguf(os.path.join(TMP, "k2.gguf"), "krea2", {
        "blocks.0.attn.wq.weight": wq,
        "first.weight": first,
        "blocks.0.mod.lin": mod,
    })
    sd = czp._read_gguf_state_dict(p)
    assert set(sd) == {"blocks.0.attn.wq.weight", "first.weight", "blocks.0.mod.lin"}
    got = sd["blocks.0.attn.wq.weight"].float().numpy()
    assert got.shape == (4, 32)
    corr = np.corrcoef(got.flatten(), wq.flatten())[0, 1]
    assert corr > 0.999, f"Q8_0 dequant off (corr {corr:.4f})"
    assert np.allclose(sd["first.weight"].float().numpy(), first, atol=1e-2)
    # ... et la conversion complete (rename + dossier) marche sur un .gguf
    def exp():
        return ({"note": "test-config"}, {
            "img_in.weight": (4, 4),
            "transformer_blocks.0.attn.to_q.weight": (4, 32),
            "transformer_blocks.0.scale_shift_table": (6, 4),
        })
    old = czp._expected_transformer_keys
    old_cache = czp.CONFIG.get("convert_cache")
    try:
        czp._expected_transformer_keys = exp
        czp.CONFIG["convert_cache"] = os.path.join(TMP, "cache")
        folder = czp._converted_folder(p)
    finally:
        czp._expected_transformer_keys = old
        czp.CONFIG["convert_cache"] = old_cache
        if old_cache is None:
            czp.CONFIG.pop("convert_cache", None)
    from safetensors.torch import load_file
    out = load_file(os.path.join(folder, "transformer",
                                 "diffusion_pytorch_model.safetensors"))
    assert out["transformer_blocks.0.scale_shift_table"].shape == (6, 4)


def test_gguf_foreign_architecture_is_refused():
    import numpy as np
    p = _write_gguf(os.path.join(TMP, "flux.gguf"), "flux", {
        "double_blocks.0.img_attn.qkv.weight": np.random.randn(4, 4).astype(np.float32)})
    try:
        czp._read_gguf_state_dict(p)
        raise AssertionError("expected RuntimeError for a non-krea2 GGUF")
    except RuntimeError as e:
        assert "not Krea 2" in str(e)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"OK {fn.__name__}")
    shutil.rmtree(TMP, ignore_errors=True)
    print(f"All {len(tests)} Krea 2 conversion tests passed.")
