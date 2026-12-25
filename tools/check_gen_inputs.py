"""Checks the positional contract of the Generate call: `_gen_inputs` (the UI list),
`_ui_generate`'s signature, `_Q_IDX` / `_Q_HISTORY_IDX` (the job queue's index map) and
`_force_edit_mode` (the Edit (references) tab) must all agree on the SAME positions.

WHY. Gradio passes `_gen_inputs` to `_ui_generate` positionally: 36 components into 36
parameters, by rank, no names involved. Everything downstream indexes that same rank --
the queue snapshots the list as it stands (`_Q_IDX` says where the prompt, the seed or
the size sit, `_Q_HISTORY_IDX` says which slot is replaced at run time) and the Edit tab
forces positions 4 and 6 to turn a Generate into an edit.

Insert one component in the middle of `_gen_inputs` and forget the matching parameter,
and every value after it shifts by one: the width lands in `image_number`, the output
folder in `save_mode`. Nothing raises. You get an image, with the wrong settings, and the
only clue is that it looks off. The queue then persists those shifted values to
`queue.json`, so the mistake survives the restart that would have revealed it.

The check is static (a regex over cz_ui.py, the standard library, no import): it belongs
to the fast CI stage, next to check_config_keys.py and check_lock.py, and it runs in a
fork that has no torch installed.

`_force_edit_mode` is optional: a fork without the Edit (references) tab (no edit LoRAs)
simply has no such function, and that is not a failure.

Usage:  python tools/check_gen_inputs.py      (exit code 1 on a drift)
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "cz_ui.py")

# The components' variable names carry UI suffixes the parameters drop (`do_esrgan_cb` ->
# `do_esrgan`). Stripping them is what keeps the name comparison from crying wolf.
_UI_SUFFIX = re.compile(r"_(cb|dd|btn|radio|slider|box)$")


def _split(items):
    return [x.strip() for x in items.replace("\n", " ").split(",") if x.strip()]


def main():
    src = open(SRC, encoding="utf-8").read()
    errors, notes = [], []

    m = re.search(r"_gen_inputs = \[(.*?)\]\n", src, re.S)
    if not m:
        print("CANNOT PARSE: no `_gen_inputs = [...]` in cz_ui.py")
        return 1
    comps = _split(m.group(1))

    m = re.search(r"def _ui_generate\((.*?)\):\n", src, re.S)
    if not m:
        print("CANNOT PARSE: no `def _ui_generate(...)` in cz_ui.py")
        return 1
    params = [p.split("=")[0].strip() for p in _split(m.group(1))]
    # `progress` is passed by keyword by Gradio, never from the list.
    positional = [p for p in params if p != "progress"]

    # 1. The arity. This is the one that silently shifts every value.
    if len(comps) != len(positional):
        errors.append("ARITY: _gen_inputs has %d component(s), _ui_generate takes %d "
                      "positional parameter(s) -- every value after the gap is passed to "
                      "the wrong parameter" % (len(comps), len(positional)))
    else:
        for i, (c, p) in enumerate(zip(comps, positional)):
            if _UI_SUFFIX.sub("", c) != p:
                notes.append("position %2d: component `%s` feeds parameter `%s`" % (i, c, p))

    # 2. The queue's index map, by NAME: its keys are the components' own names.
    m = re.search(r"_Q_IDX = \{(.*?)\}", src, re.S)
    if not m:
        notes.append("no _Q_IDX in this fork (no job queue): index map not checked")
    else:
        for key, pos in re.findall(r'"(\w+)":\s*(\d+)', m.group(1)):
            pos = int(pos)
            if pos >= len(comps):
                errors.append("_Q_IDX[%r] = %d, past the end of _gen_inputs (%d)"
                              % (key, pos, len(comps)))
            elif comps[pos] != key:
                errors.append("_Q_IDX[%r] = %d, but _gen_inputs[%d] is `%s`"
                              % (key, pos, pos, comps[pos]))

    # 3. The slot the runner overwrites with the live history.
    m = re.search(r"_Q_HISTORY_IDX = (\d+)", src)
    if m:
        pos = int(m.group(1))
        if pos >= len(comps):
            errors.append("_Q_HISTORY_IDX = %d, past the end of _gen_inputs (%d)"
                          % (pos, len(comps)))
        elif comps[pos] != "history":
            errors.append("_Q_HISTORY_IDX = %d, but _gen_inputs[%d] is `%s`, not `history` "
                          "-- the runner would overwrite that component instead"
                          % (pos, pos, comps[pos]))

    # 4. Every `_force_<x>_mode` helper. A tab that overrides the Input mode radio for its
    # own button does it by position, and there is more than one of them now (the Edit
    # tab forces the edit mode, Vision Mix forces it back off). They all have to write
    # `use_input` or `input_mode` and nothing else: a stray index silently rewrites a
    # setting the user chose.
    found = re.finditer(r"def (_force_\w*_?mode)\((.*?)\n(?=\n\ndef |\n\n@|\n\n#)",
                        src, re.S)
    seen = []
    for m in found:
        name, body = m.group(1), m.group(0)
        seen.append(name)
        forced = {int(i): v for i, v in re.findall(r"vals\[(\d+)\] = (\S+)", body)}
        if not forced:
            errors.append("%s() forces nothing: it no longer sets the mode" % name)
        for pos, val in forced.items():
            if pos >= len(comps):
                errors.append("%s() writes position %d, past the end of _gen_inputs (%d)"
                              % (name, pos, len(comps)))
            elif comps[pos] not in ("use_input", "input_mode"):
                errors.append("%s() writes position %d, which is `%s`, not the mode"
                              % (name, pos, comps[pos]))
    if not seen:
        notes.append("no _force_*_mode helper in this fork: the mode overrides are not checked")
    else:
        notes.append("mode overrides checked: " + ", ".join(sorted(seen)))

    # 4b. The Edit tab's own override, against the index map: it is the one a queued edit
    # depends on.
    m = re.search(r"def _force_edit_mode\(.*?\n(?=\n\ndef |\n\n@|\n\n#)", src, re.S)
    q = re.search(r"_Q_IDX = \{(.*?)\}", src, re.S)
    if m and q:
        forced = {int(i): v for i, v in re.findall(r"vals\[(\d+)\] = (\S+)", m.group(0))}
        idx = {k: int(v) for k, v in re.findall(r'"(\w+)":\s*(\d+)', q.group(1))}
        expected = {idx[k]: w for k, w in (("use_input", "True"), ("input_mode", "REF_MODE"))
                    if k in idx}
        if expected and forced != expected:
            errors.append("_force_edit_mode writes %s; _Q_IDX says use_input / input_mode "
                          "sit at %s -- a queued edit would run as a plain generate"
                          % (sorted(forced.items()), sorted(expected.items())))

    for n in notes:
        print("note: " + n)
    for e in errors:
        print(e)
    if errors:
        print("\n%d drift(s) in the Generate positional contract" % len(errors))
        return 1
    print("gen_inputs OK (%d component(s), the index map and the Edit positions agree)"
          % len(comps))
    return 0


if __name__ == "__main__":
    sys.exit(main())
