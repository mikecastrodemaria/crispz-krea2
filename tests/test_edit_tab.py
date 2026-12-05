"""The Edit (references) tab: the preset registry (cz_edit_loras), the pipeline entry the
tab calls (cz_pipeline.generate_omni -> generate_edit, with the edit LoRA applied for the
edit ONLY), and the tab's handlers. No GPU, no model, no network: generate_edit and the
download are stubbed.

Run:  .venv/Scripts/python -m pytest tests/test_edit_tab.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
from PIL import Image

import cz_edit_loras
import cz_pipeline
import cz_ui


@pytest.fixture
def lora_lib(tmp_path, monkeypatch):
    """A LoRA library in a temp folder, seen by cz_pipeline and cz_edit_loras alike."""
    monkeypatch.setattr(cz_pipeline, "LORAS_DIR", str(tmp_path))
    monkeypatch.setattr(cz_pipeline, "LORAS_EXTRA_DIRS", [])
    monkeypatch.setitem(cz_edit_loras.CONFIG, "edit_loras_dir", "")
    return tmp_path


@pytest.fixture
def edit_state(monkeypatch):
    """The module state the edit path touches, restored after the test."""
    for name in ("LORAS", "EDIT_LORAS", "_APPLIED_LORAS", "_APPLIED_LOKRS",
                 "_APPLIED_EDIT_LORAS"):
        monkeypatch.setattr(cz_pipeline, name, list(getattr(cz_pipeline, name)))
    for name in ("EDIT_REF_POSITION", "EDIT_SIZE_FROM_SETTINGS", "EDIT_MAX_EDGE"):
        monkeypatch.setattr(cz_pipeline, name, getattr(cz_pipeline, name))
    cz_pipeline.LORAS, cz_pipeline.EDIT_LORAS = [], []
    cz_pipeline.EDIT_REF_POSITION, cz_pipeline.EDIT_SIZE_FROM_SETTINGS = "aligned", False


def _touch(folder, name):
    p = os.path.normpath(os.path.join(str(folder), name))
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(b"x")
    return p


class _FakeEdit:
    """Stands in for cz_pipeline.generate_edit: records the call and the LoRA set that
    was REQUESTED while it ran, and pretends those LoRAs got applied."""

    def __init__(self):
        self.calls = []

    def __call__(self, images, prompt, width, height, steps, seed, **kw):
        self.calls.append(dict(n=len(images), prompt=prompt, size=(width, height),
                               steps=steps, seed=seed, loras=list(cz_pipeline.LORAS), **kw))
        cz_pipeline._APPLIED_LORAS = list(cz_pipeline.LORAS)
        return Image.new("RGB", (width, height))


# ---------------------------------------------------------------- the registry

def test_registry_lists_the_two_krea2_presets():
    assert cz_edit_loras.EDIT_PRESET in cz_edit_loras.names()
    for name in cz_edit_loras.names():
        s = cz_edit_loras.spec(name)
        assert s["repo"] and s["weights"].endswith(".safetensors") and s["adapter_name"]
    assert cz_edit_loras.spec("krea2-identity-edit-v2") is cz_edit_loras.spec(
        cz_edit_loras.EDIT_PRESET)
    assert cz_edit_loras.spec("nope") is None and cz_edit_loras.canonical_name("nope") is None


def test_status_label_round_trip(lora_lib):
    name = cz_edit_loras.EDIT_PRESET
    assert cz_edit_loras.status_label(name).endswith("\u2b07")
    assert cz_edit_loras.strip_label(cz_edit_loras.status_label(name)) == name
    _touch(lora_lib, "sub/krea2_identity_edit_v2.safetensors")
    assert cz_edit_loras.status_label(name).endswith("\u2713")
    assert cz_edit_loras.strip_label(cz_edit_loras.status_label(name)) == name


def test_a_library_copy_is_used_in_place_never_downloaded(lora_lib, monkeypatch):
    """The file the user already has in a subfolder of the library is the one that runs."""
    monkeypatch.setattr(cz_edit_loras, "_download",
                        lambda *a, **k: pytest.fail("must not download"))
    have = _touch(lora_lib, "_Krea_2/edit/KREA2_identity_edit_v2.safetensors")
    assert cz_edit_loras.resolve(cz_edit_loras.EDIT_PRESET) == have
    assert cz_edit_loras.edit_ready()


def test_missing_preset_downloads_or_raises(lora_lib, monkeypatch):
    name = cz_edit_loras.EDIT_PRESET
    assert not cz_edit_loras.edit_ready()
    with pytest.raises(FileNotFoundError):
        cz_edit_loras.resolve(name, download=False)
    got = []
    monkeypatch.setattr(cz_edit_loras, "_download",
                        lambda s, dst, progress=None: got.append(dst) or dst)
    dst = cz_edit_loras.resolve(name)
    assert got == [dst] and dst == os.path.join(str(lora_lib), cz_edit_loras.SUBDIR,
                                                "krea2-identity-edit-v2.safetensors")
    with pytest.raises(KeyError):
        cz_edit_loras.resolve("nope")


def test_is_edit_path():
    assert cz_edit_loras.is_edit_path("x/krea2_general_edit_v2.safetensors")
    assert cz_edit_loras.is_edit_path("C:/l/my_EDIT_lora.safetensors")
    assert not cz_edit_loras.is_edit_path("x/film_grain.safetensors")
    assert not cz_edit_loras.is_edit_path("")


# ---------------------------------------------------------------- the pipeline entry

def test_capabilities_say_edit_without_claiming_a_native_omni():
    assert cz_pipeline.CAPABILITIES["edit"] is True
    assert cz_pipeline.CAPABILITIES["omni"] is False


def test_edit_applies_the_default_preset_for_the_edit_only(lora_lib, edit_state, monkeypatch):
    """No preset picked, no edit LoRA in the slots: the default preset joins the user's
    slots for the edit, and the slots are back to what they were afterwards."""
    fake = _FakeEdit()
    monkeypatch.setattr(cz_pipeline, "generate_edit", fake)
    edit_file = _touch(lora_lib, "krea2_identity_edit_v2.safetensors")
    style = (_touch(lora_lib, "film_grain.safetensors"), 0.6)
    cz_pipeline.LORAS = [style]
    img = cz_pipeline.generate_omni([Image.new("RGB", (640, 480))], "new hat", "", 1024,
                                    1024, 8, 7)
    call = fake.calls[0]
    assert call["loras"] == [style, (edit_file, 1.0)]
    assert cz_pipeline.LORAS == [style]                       # restored
    assert cz_pipeline._APPLIED_EDIT_LORAS == [(edit_file, 1.0)]
    assert call["ref_positions"] == ["aligned"] and call["negative_prompt"] == ""
    assert img.size == call["size"] == (640, 480)             # Ref 1's own size


def test_slots_are_restored_when_the_edit_fails(lora_lib, edit_state, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("CUDA out of memory")
    monkeypatch.setattr(cz_pipeline, "generate_edit", boom)
    _touch(lora_lib, "krea2_identity_edit_v2.safetensors")
    with pytest.raises(RuntimeError):
        cz_pipeline.generate_omni([Image.new("RGB", (64, 64))], "x", "", 512, 512, 8, 1)
    assert cz_pipeline.LORAS == []


def test_the_tab_preset_wins_and_is_not_stacked_twice(lora_lib, edit_state, monkeypatch):
    fake = _FakeEdit()
    monkeypatch.setattr(cz_pipeline, "generate_edit", fake)
    general = _touch(lora_lib, "krea2_general_edit_v2.safetensors")
    cz_pipeline.LORAS = [(general, 1.0)]                      # the same file, in a slot
    cz_pipeline.set_edit_loras([("General edit v2", 0.8)])
    cz_pipeline.generate_omni([Image.new("RGB", (64, 64))], "x", "", 512, 512, 8, 1)
    assert fake.calls[0]["loras"] == [(general, 0.8)]         # once, at the tab's weight


def test_an_edit_lora_in_the_slots_is_enough(lora_lib, edit_state, monkeypatch):
    """The user loaded their own edit LoRA: nothing is added, nothing is downloaded."""
    fake = _FakeEdit()
    monkeypatch.setattr(cz_pipeline, "generate_edit", fake)
    monkeypatch.setattr(cz_edit_loras, "_download",
                        lambda *a, **k: pytest.fail("must not download"))
    mine = (_touch(lora_lib, "my_edit_lora.safetensors"), 0.9)
    cz_pipeline.LORAS = [mine]
    cz_pipeline.generate_omni([Image.new("RGB", (64, 64))], "x", "", 512, 512, 8, 1)
    assert fake.calls[0]["loras"] == [mine]
    assert cz_pipeline._APPLIED_EDIT_LORAS == [mine]


def test_two_references_have_the_trained_layout_and_extras_are_cut(lora_lib, edit_state,
                                                                  monkeypatch):
    fake = _FakeEdit()
    monkeypatch.setattr(cz_pipeline, "generate_edit", fake)
    _touch(lora_lib, "krea2_identity_edit_v2.safetensors")
    cz_pipeline.EDIT_REF_POSITION = "beside"                  # ignored with two refs
    refs = [Image.new("RGB", (64, 64)) for _ in range(4)]
    cz_pipeline.generate_omni(refs, "x", "", 512, 512, 8, 1)
    assert fake.calls[0]["n"] == 2
    assert fake.calls[0]["ref_positions"] == ["aligned", "beside"]


def test_no_reference_is_refused_before_anything_loads(edit_state, monkeypatch):
    monkeypatch.setattr(cz_pipeline, "generate_edit",
                        lambda *a, **k: pytest.fail("must not run"))
    with pytest.raises(ValueError):
        cz_pipeline.generate_omni([None], "x", "", 512, 512, 8, 1)


def test_edit_output_size(edit_state):
    cz_pipeline.EDIT_MAX_EDGE = 1280
    big = Image.new("RGB", (4000, 3000))
    assert cz_pipeline.edit_output_size(big, 1024, 1024) == (1280, 960)
    small = Image.new("RGB", (500, 700))                      # never enlarged, /16 grid
    w, h = cz_pipeline.edit_output_size(small, 1024, 1024)
    assert (w, h) == (cz_pipeline.round_to_multiple(500), cz_pipeline.round_to_multiple(700))
    assert w % 16 == 0 and h % 16 == 0
    cz_pipeline.set_edit_size_from_settings(True)
    assert cz_pipeline.edit_output_size(big, 1024, 768) == (1024, 768)


def test_setters_ignore_garbage(edit_state):
    assert cz_pipeline.set_edit_ref_position("beside") == "beside"
    assert cz_pipeline.set_edit_ref_position("sideways") == "beside"
    cz_pipeline.set_edit_loras([("None", 1.0), ("", 1.0)])
    assert cz_pipeline.EDIT_LORAS == []


def test_check_edit_available_reads_the_disk_only(lora_lib, monkeypatch):
    monkeypatch.setattr(cz_edit_loras, "_download",
                        lambda *a, **k: pytest.fail("must not download"))
    assert "needs one download" in cz_pipeline.check_edit_available()
    _touch(lora_lib, "krea2_identity_edit_v2.safetensors")
    assert "Edit ready" in cz_pipeline.check_edit_available()


# ---------------------------------------------------------------- the tab

def test_the_tab_is_named_like_the_rest_of_the_family():
    assert cz_ui.HAS_EDIT and cz_ui.REF_MODE == cz_ui.EDIT_MODE == "Edit (references)"
    assert cz_ui.REF_TAG == "edit"


def test_edit_button_forces_the_mode(monkeypatch):
    seen = {}

    def fake_generate(*args, progress=None):
        seen["use_input"], seen["mode"] = args[4], args[6]
        return "ok"
    monkeypatch.setattr(cz_ui, "_ui_generate", fake_generate)
    args = ["p", "", [], False, False, None, "Upscale / img2img"] + [None] * 10
    assert cz_ui._ui_edit_generate(*args, progress=None) == "ok"
    assert seen == {"use_input": True, "mode": cz_ui.EDIT_MODE}


def test_preset_pick_moves_the_slider_and_sets_the_pipeline(lora_lib, edit_state):
    have = _touch(lora_lib, "krea2_general_edit_v2.safetensors")
    label = cz_edit_loras.status_label("General edit v2")
    dd, note, slider = cz_ui._ui_edit_lora_pick(label, 0.3, progress=lambda *a, **k: None)
    assert cz_pipeline.EDIT_LORAS == [(have, 1.0)]            # the preset's advised weight
    assert slider["value"] == 1.0 and "General edit v2" in note
    cz_ui._ui_edit_lora_apply(label, 0.7, progress=lambda *a, **k: None)
    assert cz_pipeline.EDIT_LORAS == [(have, 0.7)]
    _dd, note = cz_ui._ui_edit_lora_apply("None", 1.0, progress=lambda *a, **k: None)
    assert cz_pipeline.EDIT_LORAS == [] and cz_edit_loras.EDIT_PRESET in note


def test_a_failed_download_is_a_message_not_a_crash(lora_lib, edit_state, monkeypatch):
    def offline(s, dst, progress=None):
        raise RuntimeError("download failed: offline")
    monkeypatch.setattr(cz_edit_loras, "_download", offline)
    _dd, note = cz_ui._ui_edit_lora_apply(cz_edit_loras.status_label("General edit v2"), 1.0,
                                          progress=lambda *a, **k: None)
    assert "Edit LoRA error" in note and cz_pipeline.EDIT_LORAS == []


def test_example_prompt_button(lora_lib):
    out = cz_ui._ui_edit_lora_prompt("None", "mine")
    assert out["value"] == cz_edit_loras.spec(cz_edit_loras.EDIT_PRESET)["prompt"]


def test_ref_position_radio_and_metadata(edit_state, monkeypatch):
    saved = {}
    monkeypatch.setattr(cz_ui, "_save_prefs_keys", lambda d: saved.update(d))
    cz_ui._ui_set_edit_ref_position(cz_ui._EDIT_POS_LABELS["beside"])
    assert cz_pipeline.EDIT_REF_POSITION == "beside" and saved == {"edit_ref_position": "beside"}
    assert cz_ui._ref_extra(1) == {"refs": 1, "edit_ref_position": "beside"}
    assert cz_ui._ref_extra(2)["edit_ref_position"] == "aligned+beside"
    cz_ui._ui_set_edit_size(True)
    assert cz_pipeline.EDIT_SIZE_FROM_SETTINGS is True and saved["edit_size_from_settings"] is True


def test_queue_snapshot_carries_the_edit_state(lora_lib, edit_state, monkeypatch):
    have = _touch(lora_lib, "krea2_general_edit_v2.safetensors")
    cz_pipeline.set_edit_loras([("General edit v2", 0.8)])
    cz_pipeline.set_edit_ref_position("beside")
    ms = cz_ui._q_model_state()
    assert ms["edit_loras"] == [(have, 0.8)] and ms["edit_ref_position"] == "beside"
    cz_pipeline.set_edit_loras([])
    cz_pipeline.set_edit_ref_position("aligned")
    for setter in ("set_zimage_model", "set_zimage_transformer", "set_loras", "set_sampler",
                   "set_schedule"):
        monkeypatch.setattr(cz_ui, setter, lambda *a, **k: None)
    monkeypatch.setattr(cz_pipeline, "set_text_encoder", lambda *a, **k: None)
    cz_ui._q_restore_model_state(ms)
    assert cz_pipeline.EDIT_LORAS == [(have, 0.8)] and cz_pipeline.EDIT_REF_POSITION == "beside"
