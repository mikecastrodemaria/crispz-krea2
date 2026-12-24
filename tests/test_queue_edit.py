"""The Edit (references) tab can be stacked in the job queue.

An edit is NOT a job kind of its own: `_ui_edit_generate` is `_ui_generate` with
use_input and input_mode forced by POSITION in `_gen_inputs`, so `+ Queue (edit)` only
has to force the same two positions in the snapshot. Both paths go through ONE helper
(`_force_edit_mode`) and this file is what keeps them there.

Why it is worth a file of its own: the failure mode is silent. Insert a component into
`_gen_inputs`, or force the mode in one path and not the other, and a queued edit runs
as a plain txt2img / img2img -- a plausible image, no exception, nothing in the log.

Run:  .venv/Scripts/python tests/test_queue_edit.py
No GPU, no model, no render: only the snapshot helpers are exercised.
"""
import inspect
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image  # noqa: E402

import cz_ui  # noqa: E402

TMP = tempfile.mkdtemp(prefix="cz_qedit_")

# len(_gen_inputs) in build_ui. Not asserted against the UI (building it needs a model):
# the tests below pin the POSITIONS, which is what actually breaks.
N_GEN_INPUTS = 36


def _isolate():
    """The queue store goes to a test folder and the queue starts empty."""
    cz_ui._Q_STORE = os.path.join(TMP, "queue.json")
    cz_ui._Q_ASSETS = os.path.join(TMP, "assets")
    cz_ui.Q_PERSIST = True
    for p in (cz_ui._Q_STORE, cz_ui._Q_STORE + ".tmp"):
        if os.path.exists(p):
            os.remove(p)


def _vals(prompt="turn the jacket red", n=N_GEN_INPUTS):
    """A snapshot as the Generate tab hands it over: txt2img, Input Image NOT ticked.
    That is the case that matters, since the Edit button is what flips those two."""
    vals = [None] * n
    vals[cz_ui._Q_IDX["prompt"]] = prompt
    vals[cz_ui._Q_IDX["use_input"]] = False
    vals[cz_ui._Q_IDX["input_mode"]] = "txt2img"
    vals[cz_ui._Q_IDX["width"]] = 1024
    vals[cz_ui._Q_IDX["height"]] = 1024
    vals[cz_ui._Q_IDX["gen_steps"]] = 8
    vals[cz_ui._Q_IDX["image_number"]] = 1
    vals[cz_ui._Q_IDX["seed"]] = 42
    return vals


def test_the_helper_touches_exactly_use_input_and_input_mode():
    """The helper writes by position. This pins those positions to the index map, so a
    component inserted into _gen_inputs fails HERE and not as a wrong render at 3 a.m."""
    before = [None] * N_GEN_INPUTS
    after = cz_ui._force_edit_mode(before)
    assert len(after) == len(before), "the snapshot changed length"
    changed = {i for i, (a, b) in enumerate(zip(before, after)) if a != b}
    assert changed == {cz_ui._Q_IDX["use_input"], cz_ui._Q_IDX["input_mode"]}, \
        f"forced {sorted(changed)}, the index map says " \
        f"{sorted((cz_ui._Q_IDX['use_input'], cz_ui._Q_IDX['input_mode']))}"
    assert after[cz_ui._Q_IDX["use_input"]] is True
    assert after[cz_ui._Q_IDX["input_mode"]] == cz_ui.REF_MODE


def test_the_caller_s_values_are_not_mutated():
    """The live UI must keep its own state: queueing an edit does not tick Input Image
    in the Generate tab behind the user's back."""
    before = _vals()
    copy = list(before)
    cz_ui._force_edit_mode(before)
    assert before == copy, "the helper mutated the caller's list"


def test_both_edit_paths_go_through_the_helper():
    """The Edit button and '+ Queue (edit)' must not re-inline the positions: one place
    knows, or they drift."""
    for fn in (cz_ui._ui_edit_generate, cz_ui._ui_queue_add_edit):
        src = inspect.getsource(fn)
        assert "_force_edit_mode" in src, \
            f"{fn.__name__} forces the mode on its own instead of calling the helper"


def test_queue_add_edit_stacks_a_reference_job():
    _isolate()
    items = []
    cz_ui._ui_queue_add_edit(*_vals(), items)
    assert len(items) == 1, "no job stacked"
    vals = items[0]["vals"]
    assert vals[cz_ui._Q_IDX["use_input"]] is True, "Input Image not forced"
    assert vals[cz_ui._Q_IDX["input_mode"]] == cz_ui.REF_MODE, "mode not forced"
    assert vals[cz_ui._Q_IDX["prompt"]] == "turn the jacket red"


def test_plain_queue_add_stays_what_the_ui_says():
    """The edit path must not leak into the normal one: '+ Queue' keeps txt2img."""
    _isolate()
    items = []
    cz_ui._ui_queue_add(*_vals(), items)
    vals = items[0]["vals"]
    assert vals[cz_ui._Q_IDX["use_input"]] is False
    assert vals[cz_ui._Q_IDX["input_mode"]] == "txt2img"


def test_the_label_tells_an_edit_from_an_img2img():
    """A queue of 20 jobs is read in the list, not in the log. An edit that reads
    'img2img' is a job you cannot find again."""
    _isolate()
    items = []
    cz_ui._ui_queue_add_edit(*_vals(), items)
    label = items[0]["label"]
    assert "edit" in label, f"the label does not say edit: {label!r}"
    assert "img2img" not in label, f"an edit labelled img2img: {label!r}"
    # ... and a real img2img still says img2img.
    v = _vals("a red car")
    v[cz_ui._Q_IDX["use_input"]] = True
    v[cz_ui._Q_IDX["input_mode"]] = "img2img"
    cz_ui._ui_queue_add(*v, items)
    assert "img2img" in items[1]["label"], items[1]["label"]


def test_ref1_survives_a_restart():
    """The references are PIL images inside the snapshot. _q_json_ready walks the list and
    writes them next to the queue: an edit queued tonight must still have its source
    tomorrow morning."""
    _isolate()
    items = []
    v = _vals()
    v[7] = Image.new("RGB", (64, 48), (200, 30, 30))   # ref1
    cz_ui._ui_queue_add_edit(*v, items)
    restored = cz_ui._q_load()
    assert len(restored) == 1, "nothing restored"
    ref = restored[0]["vals"][7]
    assert isinstance(ref, Image.Image), f"ref1 came back as {type(ref).__name__}"
    assert ref.size == (64, 48)
    assert restored[0]["vals"][cz_ui._Q_IDX["input_mode"]] == cz_ui.REF_MODE, \
        "the reference mode did not survive the save"


def test_the_edit_state_is_part_of_the_snapshot():
    """Three edits with three different presets in one queue: each job has to restore its
    own. These keys are what makes that work, so they are not optional."""
    _isolate()
    items = []
    cz_ui._ui_queue_add_edit(*_vals(), items)
    ms = items[0]["ms"]
    for k in ("edit_loras", "edit_ref_position", "edit_size_from_settings"):
        assert k in ms, f"{k} missing from the model-state snapshot"


if __name__ == "__main__":
    for fn in (test_the_helper_touches_exactly_use_input_and_input_mode,
               test_the_caller_s_values_are_not_mutated,
               test_both_edit_paths_go_through_the_helper,
               test_queue_add_edit_stacks_a_reference_job,
               test_plain_queue_add_stays_what_the_ui_says,
               test_the_label_tells_an_edit_from_an_img2img,
               test_ref1_survives_a_restart,
               test_the_edit_state_is_part_of_the_snapshot):
        fn()
        print(f"OK {fn.__name__}")
    print("All Edit-queue tests passed.")
