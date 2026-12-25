"""The Input mode follows the tab that is open; the radio is hidden but still read.

The radio used to sit in the left column and silently decide what the main Generate button
did, duplicating the tabs right under it: being in the Edit (references) tab and having to
tell a radio that you mean an edit is asking twice. Since 23/12/2026 the tab sets it
(crispz-moss, fcc0c5f) and the radio is hidden.

Hidden, not removed, and that distinction is the whole point: `_ui_generate` routes on it,
the job queue snapshots it (`_Q_IDX["input_mode"]`) and the X/Y/Z grids tell an edit cell
apart by it. Drop the component and all three lose the mode.

Run:  .venv/Scripts/python tests/test_input_mode.py
No GPU, no model, no render.
"""
import inspect
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cz_ui  # noqa: E402

SRC = inspect.getsource(cz_ui)


class _Evt:
    """A stand-in for gr.SelectData: the handler only reads `.value`, the tab's label."""

    def __init__(self, value):
        self.value = value


def _tab_labels():
    """The labels of the tabs inside the input group, as build_ui writes them."""
    blk = SRC[SRC.index("with gr.Tabs() as input_tabs:"):SRC.index('with gr.Tab("Settings")')]
    return re.findall(r'with gr\.Tab\(\s*"([^"]+)"', blk)


def test_the_edit_tab_means_an_edit():
    assert cz_ui._ui_input_tab_mode(_Evt(cz_ui.REF_MODE)) == cz_ui.REF_MODE


def test_every_other_tab_means_upscale():
    """Describe, Vision Mix, Remove BG, Inpaint and Face Swap are not modes. Vision Mix is
    the one that bites: it blends its own references into a prompt and then runs a
    Generate, so inheriting the edit mode would edit Ref 1 instead."""
    labels = _tab_labels()
    assert labels, "no tab label found in the input group"
    for lbl in labels:
        assert cz_ui._ui_input_tab_mode(_Evt(lbl)) == cz_ui.IMG2IMG_MODE, \
            "the %r tab sets the edit mode" % lbl


def test_an_unknown_or_missing_label_falls_back():
    for v in (None, "", "Some Future Tab"):
        assert cz_ui._ui_input_tab_mode(_Evt(v)) == cz_ui.IMG2IMG_MODE


def test_the_button_and_the_tab_agree_on_the_mode():
    """Two paths set the mode: the tab, and the Edit button that forces it for its own
    run. They have to write the SAME value, or a queued edit and a tab-driven one
    diverge."""
    forced = cz_ui._force_edit_mode([None] * 36)[cz_ui._Q_IDX["input_mode"]]
    assert forced == cz_ui._ui_input_tab_mode(_Evt(cz_ui.REF_MODE))


def test_the_radio_is_hidden_but_still_there():
    m = re.search(r"input_mode = gr\.Radio\((.*?)\)\n", SRC, re.S)
    assert m, "the Input mode radio is gone: _ui_generate, the queue and the X/Y/Z grids read it"
    assert "visible=False" in m.group(1), "the radio is visible again, it duplicates the tabs"
    assert "IMG2IMG_MODE" in m.group(1) and "REF_MODE" in m.group(1), \
        "the radio hardcodes a mode string instead of the constants the handler returns"


def test_the_tabs_are_wired_to_the_mode():
    m = re.search(r"input_tabs\.select\(([^\n]*)\)\n", SRC)
    assert m, "the input tabs no longer set the mode: the radio is back to manual"
    assert "_ui_input_tab_mode" in m.group(1) and "input_mode" in m.group(1)


if __name__ == "__main__":
    for fn in (test_the_edit_tab_means_an_edit,
               test_every_other_tab_means_upscale,
               test_an_unknown_or_missing_label_falls_back,
               test_the_button_and_the_tab_agree_on_the_mode,
               test_the_radio_is_hidden_but_still_there,
               test_the_tabs_are_wired_to_the_mode):
        fn()
        print("OK %s" % fn.__name__)
    print("All Input mode tests passed.")
