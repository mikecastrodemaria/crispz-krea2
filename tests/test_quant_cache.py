"""Unit tests for the Krea 2 quantization cache (cz_pipeline).
The heavy load/save is STUBBED (no model, no GPU): we test the cache logic -
keying on the ORIGINAL file, hit/miss, survival of a convert-cache purge,
legacy-entry migration, invalidation, prune, off switch.

Run:  .venv/Scripts/python tests/test_quant_cache.py
"""
import json
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cz_pipeline as czp  # noqa: E402

TMP = tempfile.mkdtemp(prefix="cz_k2quant_")


class _FakeModel:
    def save_pretrained(self, dst, safe_serialization=True):
        assert safe_serialization is False, \
            "torchao tensors MUST be saved with safe_serialization=False"
        os.makedirs(dst, exist_ok=True)
        with open(os.path.join(dst, "diffusion_pytorch_model.bin"), "wb") as f:
            f.write(b"quantized-weights")
        with open(os.path.join(dst, "config.json"), "w") as f:
            json.dump({"fake": True}, f)


def _with_cache(fn):
    calls = []
    old_mon = czp._load_monitor
    old_cache = czp.CONFIG.get("quant_cache")

    def fake_monitor(label, loader):
        calls.append(label)
        if "pre-quantized" in label:
            return "FROM_CACHE"
        loader_result = None
        return _FakeModel()
    try:
        czp._load_monitor = fake_monitor
        czp.CONFIG["quant_cache"] = os.path.join(TMP, "cache")
        return fn(calls)
    finally:
        czp._load_monitor = old_mon
        czp.CONFIG["quant_cache"] = old_cache
        if old_cache is None:
            czp.CONFIG.pop("quant_cache", None)


def _fake_file(name):
    """Un 'checkpoint original' single-file."""
    p = os.path.join(TMP, name)
    with open(p, "wb") as f:
        f.write(b"x" * 64)
    return p


def _loader_marker(calls_list, folder):
    """repo_loader stub: enregistre qu'une CONVERSION aurait eu lieu."""
    def loader():
        calls_list.append("CONVERTED")
        return folder
    return loader


def test_miss_saves_then_hit_without_any_conversion():
    def run(calls):
        src = _fake_file("modelA.safetensors")
        conv = []
        m = czp._load_transformer_quant_cached(
            src, _loader_marker(conv, os.path.join(TMP, "convA")), {}, "direct")
        assert isinstance(m, _FakeModel) and conv == ["CONVERTED"]
        # HIT: PAS de conversion du tout (repo_loader jamais appele)
        conv2 = []
        m2 = czp._load_transformer_quant_cached(
            src, _loader_marker(conv2, "unused"), {}, "direct")
        assert m2 == "FROM_CACHE" and conv2 == []
        return True
    assert _with_cache(run)


def test_key_survives_convert_cache_purge():
    """LE bug du 23/08: purger krea2_convert ne doit PAS invalider la forme
    quantifiee (la cle vient du FICHIER ORIGINAL, pas du dossier converti)."""
    def run(calls):
        src = _fake_file("modelB.safetensors")
        convdir = os.path.join(TMP, "convB")
        os.makedirs(convdir, exist_ok=True)
        conv = []
        czp._load_transformer_quant_cached(src, _loader_marker(conv, convdir),
                                           {}, "direct")
        shutil.rmtree(convdir)                     # purge du cache de conversion
        conv2 = []
        m = czp._load_transformer_quant_cached(src, _loader_marker(conv2, "x"),
                                               {}, "direct")
        assert m == "FROM_CACHE" and conv2 == [], \
            "a convert-cache purge must not trigger reconversion"
        return True
    assert _with_cache(run)


def test_legacy_entry_is_migrated_not_reserialized():
    """Entree a cle historique (nom base sur le dossier converti): adoptee par
    renommage + re-stamp, sans reconversion ni re-serialisation."""
    def run(calls):
        src = _fake_file("modelC.safetensors")
        root = czp._quant_cache_dir()
        os.makedirs(root, exist_ok=True)
        legacy = os.path.join(root, "modelC_694902256e726ba6_606c3f8f39a673a6")
        os.makedirs(legacy)
        with open(os.path.join(legacy, "config.json"), "w") as f:
            json.dump({"fake": True}, f)
        with open(os.path.join(legacy, "diffusion_pytorch_model.bin"), "wb") as f:
            f.write(b"legacy-quantized")
        with open(os.path.join(legacy, "source.json"), "w") as f:
            json.dump({"sig": "OLD|folder|based|float8_weight_only"}, f)
        conv = []
        m = czp._load_transformer_quant_cached(src, _loader_marker(conv, "x"),
                                               {}, "direct")
        assert m == "FROM_CACHE" and conv == [], "migration must avoid reconversion"
        assert not os.path.isdir(legacy), "legacy folder must be renamed"
        # la nouvelle entree porte la nouvelle sig
        entries = [d for d in os.listdir(root) if d.startswith("modelC")]
        assert len(entries) == 1
        st = json.load(open(os.path.join(root, entries[0], "source.json")))
        assert st.get("migrated_from") and czp.QUANT_MODE in st["sig"]
        # rechargement suivant: hit direct classique
        conv2 = []
        assert czp._load_transformer_quant_cached(
            src, _loader_marker(conv2, "x"), {}, "direct") == "FROM_CACHE"
        assert conv2 == []
        return True
    assert _with_cache(run)


def test_source_change_invalidates():
    def run(calls):
        src = _fake_file("modelD.safetensors")
        conv = []
        czp._load_transformer_quant_cached(src, _loader_marker(conv, "d1"), {}, "l1")
        time.sleep(0.02)
        with open(src, "wb") as f:                 # fichier source modifie
            f.write(b"y" * 128)
        os.utime(src, (time.time() + 5, time.time() + 5))
        conv2 = []
        czp._load_transformer_quant_cached(src, _loader_marker(conv2, "d2"), {}, "l2")
        assert conv2 == ["CONVERTED"], "a changed source must reconvert"
        return True
    assert _with_cache(run)


def test_quant_mode_is_part_of_the_key():
    def run(calls):
        src = _fake_file("modelE.safetensors")
        old = czp.QUANT_MODE
        try:
            czp.QUANT_MODE = "float8_weight_only"
            c1 = []
            czp._load_transformer_quant_cached(src, _loader_marker(c1, "e"), {}, "l1")
            czp.QUANT_MODE = "int8_weight_only"
            c2 = []
            czp._load_transformer_quant_cached(src, _loader_marker(c2, "e"), {}, "l2")
            assert c1 == ["CONVERTED"] and c2 == ["CONVERTED"]
        finally:
            czp.QUANT_MODE = old
        return True
    assert _with_cache(run)


def test_prune_evicts_lru():
    def run(calls):
        old_cap = czp.CONFIG.get("quant_cache_max_gb")
        try:
            czp.CONFIG["quant_cache_max_gb"] = 1e-7
            s1, s2 = _fake_file("modelF.safetensors"), _fake_file("modelG.safetensors")
            czp._load_transformer_quant_cached(s1, _loader_marker([], "f"), {}, "l1")
            time.sleep(0.05)
            czp._load_transformer_quant_cached(s2, _loader_marker([], "g"), {}, "l2")
            root = czp._quant_cache_dir()
            left = [d for d in os.listdir(root) if d.startswith(("modelF", "modelG"))]
            assert len(left) == 1, "LRU eviction expected"
        finally:
            czp.CONFIG["quant_cache_max_gb"] = old_cap
            if old_cap is None:
                czp.CONFIG.pop("quant_cache_max_gb", None)
        return True
    assert _with_cache(run)


def test_off_disables_the_dir():
    old = czp.CONFIG.get("quant_cache")
    try:
        czp.CONFIG["quant_cache"] = "off"
        assert czp._quant_cache_dir() is None
    finally:
        czp.CONFIG["quant_cache"] = old
        if old is None:
            czp.CONFIG.pop("quant_cache", None)


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items())
             if k.startswith("test_") and callable(v)]
    for fn in tests:
        fn()
        print(f"OK {fn.__name__}")
    shutil.rmtree(TMP, ignore_errors=True)
    print(f"All {len(tests)} quant-cache tests passed.")
