"""The registry of the Krea 2 EDIT LoRAs (the presets of the Edit (references) tab).

Krea 2 has no edit pipeline in diffusers: instruction editing goes through community
LoRAs that teach the base model to read a source image (cz_krea2_edit builds the
conditioning they expect). This module only knows WHERE those LoRAs are: their Hugging
Face file, the names under which a LoRA library may already hold them, and the folder a
missing one is downloaded to on its first use.

Same shape as the registry of crispz-moss / crispz-klein / crispz-qwen-edit, so that the
tab and `config.txt` read alike across the family. Only LoRAs verified on Krea 2 are
listed: announcing a file that does not load would be promising a capability that breaks.

Can be overridden in config.txt:
    "edit_loras_dir": "",
    "edit_loras": {"My-Preset": {"repo": "...", "weights": "x.safetensors",
                                 "adapter_name": "my-preset", "prompt": "...",
                                 "inputs": 1, "weight": 1.0},
                   "General edit v2": null}          # null removes a built-in preset
"""
import os

from cz_core import split_dir_spec  # noqa: E402
from cz_core import CONFIG, _log, _dbg

# The order = the dropdown's order. inputs = the number of images the LoRA was trained
# to read (2 = a scene + a subject to place in it). 'weights' is the file inside 'repo';
# 'local_names' are other names a library may hold the SAME weights under.
EDIT_REPO = "conradlocke/krea2-identity-edit"
EDIT_PRESET = "Identity edit v2"
EDIT_PROMPT = "The same person, sitting at a cafe terrace in Paris, golden hour."
EDIT_LICENCE = ("the author's own licence (LICENSE_V2.md in the repo), on top of the "
                "Krea 2 terms of the base model: read both before a client job.")
EDIT_LORA_SPECS = {
    EDIT_PRESET: {
        "repo": EDIT_REPO,
        "weights": "krea2_identity_edit_v2.safetensors",
        "adapter_name": "krea2-identity-edit-v2",
        "prompt": EDIT_PROMPT,
        "inputs": 2, "base": "krea2",
        "weight": 1.0,
        "licence": EDIT_LICENCE,
        "note": "Keeps WHO is in the picture: new pose, outfit, place or framing around "
                "the same person. Ref 2 (optional) = a subject to place into Ref 1.",
        "local_names": []},
    "General edit v2": {
        "repo": EDIT_REPO,
        "weights": "krea2_general_edit_v2.safetensors",
        "adapter_name": "krea2-general-edit-v2",
        "prompt": "Change the background to a snowy mountain landscape.",
        "inputs": 1, "base": "krea2",
        "weight": 1.0,
        "licence": EDIT_LICENCE,
        "note": "The general editor: add, remove, recolor, relight, restyle, replace a "
                "background.",
        "local_names": []},
}

SUBDIR = "_hf-edit"

# The INPAINT LoRA (cz_krea2_anypaint). Kept OUT of EDIT_LORA_SPECS on purpose: it is not
# an Edit (references) preset -- its conditioning is another one, and picking it in that
# tab's dropdown would run an edit the LoRA was never trained for. It shares the storage
# and the download of the edit presets (spec / resolve / is_downloaded know it by name).
INPAINT_PRESET = "AnyPaint"
INPAINT_LORA_SPECS = {
    INPAINT_PRESET: {
        "repo": "yijunwang2/krea2-anypaint",
        "weights": "krea2_anypaint_rank32.safetensors",
        "adapter_name": "krea2-anypaint-rank32",
        "inputs": 1, "base": "krea2",
        "weight": 1.0,
        "licence": "the Krea 2 Community License (LICENSE.pdf in the repo): read it before "
                   "a client job.",
        "note": "Mask inpainting and outpainting: white = painted, black = kept.",
        "local_names": []},
}


def _apply_config_overrides(specs):
    """config 'edit_loras': a dict name -> spec (an addition/replacement) or null (a removal)."""
    extra = CONFIG.get("edit_loras")
    if not isinstance(extra, dict):
        return specs
    out = dict(specs)
    for name, spec in extra.items():
        if spec is None:
            out.pop(name, None)
        elif isinstance(spec, dict) and spec.get("repo") and spec.get("weights"):
            s = dict(spec)
            s.setdefault("adapter_name", name.lower().replace(" ", "-"))
            s.setdefault("prompt", "")
            s.setdefault("inputs", 1)
            out[name] = s
        else:
            _log(f"edit_loras['{name}'] ignored: needs 'repo' and 'weights'")
    return out


SPECS = _apply_config_overrides(EDIT_LORA_SPECS)


def names():
    """The presets' names, in the registry's order."""
    return list(SPECS)


def spec(name):
    """A preset's spec (None when unknown). It tolerates the adapter_name and the case."""
    if not name:
        return None
    if name in SPECS:
        return SPECS[name]
    low = str(name).strip().lower()
    for n, s in list(SPECS.items()) + list(INPAINT_LORA_SPECS.items()):
        if n.lower() == low or s.get("adapter_name", "").lower() == low:
            return s
    return None


def canonical_name(name):
    """The registry name for a name/adapter_name (None when unknown)."""
    s = spec(name)
    if s is None:
        return None
    for n, v in SPECS.items():
        if v is s:
            return n
    return None


def default_preset():
    """The preset applied when the tab's dropdown is on 'None': EDIT_PRESET, or the first
    one left when the config removed it. None when the registry is empty."""
    if EDIT_PRESET in SPECS:
        return EDIT_PRESET
    return next(iter(SPECS), None)


def edit_loras_dir():
    """The folder of the downloaded edit LoRAs: the 'edit_loras_dir' config, otherwise
    <LORAS_DIR>/_hf-edit (LORAS_DIR read at call time: the UI can change it)."""
    d = (CONFIG.get("edit_loras_dir") or "").strip()
    if d:
        return d
    return os.path.join(lora_dirs()[0], SUBDIR)


def local_path(name):
    """The expected local path of the preset (whether it exists or not)."""
    s = spec(name)
    if s is None:
        return None
    return os.path.join(edit_loras_dir(), s["adapter_name"] + ".safetensors")


def _candidates(s):
    """The file names under which a preset may already exist in a library."""
    return ([s["adapter_name"] + ".safetensors", os.path.basename(s["weights"])]
            + list(s.get("local_names") or []))


def available_path(name, index=None):
    """The local path of the preset when it is already on disk (the _hf-edit folder OR a
    LoRA library), otherwise None. It never downloads."""
    s = spec(name)
    if s is None:
        return None
    p = local_path(name)
    if os.path.isfile(p):
        return p
    return find_local(_candidates(s), index=index)


def is_downloaded(name, index=None):
    return available_path(name, index=index) is not None


def resolve(name, download=True, progress=None):
    """The local path of the preset's LoRA; it downloads it from the hub when absent (and
    download=True). Raises KeyError on an unknown preset, FileNotFoundError when absent and
    download=False, RuntimeError when the download fails."""
    s = spec(name)
    if s is None:
        known = ", ".join(list(SPECS) + list(INPAINT_LORA_SPECS))
        raise KeyError(f"unknown edit LoRA preset: {name!r} (known: {known})")
    dst = local_path(name)
    if os.path.isfile(dst):
        return dst
    # Already in a LoRA library (the main one or the extras) -> used where it is,
    # nothing is downloaded or copied.
    found = find_local(_candidates(s))
    if found:
        _dbg(f"edit LoRA {name}: using existing file {found}")
        return found
    if not download:
        raise FileNotFoundError(dst)
    return _download(s, dst, progress)


def lora_dirs():
    """The LoRA folders (the main one + the extras) WITHOUT importing cz_pipeline when it
    is absent (torch): the same priorities env > preferences > config as cz_pipeline."""
    import sys
    cp = sys.modules.get("cz_pipeline")
    if cp is not None and hasattr(cp, "_lora_dirs"):
        return cp._lora_dirs()
    from cz_core import HERE, _prefs
    main = (os.environ.get("LORAS_DIR") or _prefs.get("loras_dir")
            or CONFIG.get("loras_dir") or os.path.join(HERE, "loras"))
    extra = (os.environ["LORAS_EXTRA_DIRS"] if "LORAS_EXTRA_DIRS" in os.environ
             else (_prefs.get("loras_extra_dirs") or CONFIG.get("loras_extra_dirs") or []))
    if isinstance(extra, str):
        extra = split_dir_spec(extra)
    dirs = [main]
    for d in extra:
        d = str(d or "").strip()
        if d and d not in dirs:
            dirs.append(d)
    return dirs


def local_index():
    """{lowercase_file_name: path} of every .safetensors of the LoRA folders (the main one
    first: it wins on an equal name). A single disk walk, to be passed to find_local /
    is_downloaded / catalog when several presets are queried."""
    idx = {}
    for d in lora_dirs():
        if not os.path.isdir(d):
            continue
        for root, _dirs, files in os.walk(d):
            for f in files:
                k = f.lower()
                if k.endswith(".safetensors") and k not in idx:
                    idx[k] = os.path.join(root, f)
    return idx


def find_local(filenames, index=None):
    """The first file whose name (case-insensitive) is in `filenames`, looked for in the
    LoRA folders (index = a local_index() already built). None when absent."""
    if index is None:
        index = local_index()
    for f in filenames:
        p = index.get(str(f).lower()) if f else None
        if p:
            return p
    return None


def _download(s, dst, progress=None):
    """hf_hub_download -> an atomic copy to dst (a stable ASCII name). The copy goes
    through a .tmp renamed at the end: a download cut short never leaves a truncated
    file under the final name (a truncated safetensors loads as garbage or not at all)."""
    import shutil
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    from huggingface_hub import hf_hub_download
    from cz_core import _apply_hf_token
    _apply_hf_token(CONFIG.get("hf_token"))
    _log(f"edit LoRA: downloading {s['repo']}/{s['weights']} -> {dst}")
    if progress:
        progress(0.0, f"Downloading {s['repo']} ...")
    try:
        src = hf_hub_download(s["repo"], s["weights"])
    except Exception as e:
        raise RuntimeError(f"download failed for {s['repo']}/{s['weights']}: {e}") from e
    tmp = dst + ".tmp"
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)
    _dbg(f"edit LoRA stored: {dst} ({os.path.getsize(dst) / 1024**2:.0f} MB)")
    if progress:
        progress(1.0, "Downloaded.")
    return dst


def status_label(name, index=None):
    """The label for the UI: 'Name ✓' when it is on disk already (the _hf-edit folder or a
    LoRA library), 'Name ⬇' otherwise."""
    return f"{name} {'✓' if is_downloaded(name, index=index) else '⬇'}"


def strip_label(label):
    """The inverse of status_label (the dropdown returns the label)."""
    if not label:
        return ""
    return str(label).rstrip(" ✓⬇").strip()


def edit_ready(index=None):
    """True when at least one edit LoRA of the registry is on disk. Nothing is downloaded
    here; the Edit tab fetches the preset on its first use."""
    try:
        if index is None:
            index = local_index()
        return any(is_downloaded(n, index=index) for n in SPECS)
    except Exception as e:
        _log(f"edit LoRA lookup failed: {e}")
        return False


def is_edit_path(path):
    """True when `path` is a file of the registry (by its name), or is named like an edit
    LoRA. Used to tell whether the user's own LoRA slots already carry an edit LoRA, in
    which case the tab must not stack a second one on top."""
    base = os.path.basename(str(path or "")).lower()
    if not base:
        return False
    for s in SPECS.values():
        if base in (c.lower() for c in _candidates(s)):
            return True
    return "edit" in base


def is_inpaint_path(path):
    """True when `path` is the inpaint LoRA's file (by its name)."""
    base = os.path.basename(str(path or "")).lower()
    return bool(base) and any(base in (c.lower() for c in _candidates(s))
                              for s in INPAINT_LORA_SPECS.values())


def catalog():
    """A light list for caps / the UI: [{name, adapter_name, repo, prompt, inputs,
    base, licence, downloaded}] - without downloading anything."""
    idx = local_index()
    return [{"name": n, "adapter_name": s["adapter_name"], "repo": s["repo"],
             "prompt": s.get("prompt", ""), "inputs": int(s.get("inputs", 1)),
             "base": s.get("base", ""), "licence": s.get("licence", ""),
             "downloaded": is_downloaded(n, index=idx)}
            for n, s in SPECS.items()]
