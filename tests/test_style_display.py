"""Unit tests for the style picker's display layer (cz_prompt.style_meta / style_choices).

WHAT THIS GUARDS: a style's NAME is its identity (presets, metadata, CLI, thumbnails) and
must reach the pipeline untouched; only the LABEL shown in the picker is shortened. The
ticked styles must always be listed, first, whatever the search and the category filter.

Run:  .venv/Scripts/python tests/test_style_display.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cz_prompt as P  # noqa: E402


def test_meta_strips_the_category_prefix():
    assert P.style_meta("OF Surreal & Experimental: Low Poly") == \
        ("Surreal & Experimental", "Low Poly")
    assert P.style_meta("artstyle-cubist") == ("Art style", "Cubist")
    assert P.style_meta("ads-food photography") == ("Advertising", "Food photography")
    assert P.style_meta("sai-comic book") == ("SAI", "Comic book")
    assert P.style_meta("mre-dark-dream") == ("MRE", "Dark dream")
    assert P.style_meta("MK Punk Collage") == ("MK", "Punk Collage")
    assert P.style_meta("Fooocus Sharp") == ("Fooocus", "Sharp")


def test_meta_falls_back_on_the_source_file():
    # no known prefix: the name is kept whole, the category comes from the file
    assert P.style_meta("Neo-Baroque", "sdxl_styles_diva") == ("Diva", "Neo-Baroque")
    assert P.style_meta("Whatever", "") == ("Other", "Whatever")
    assert P.style_meta("OF : ", "") == ("Other", "OF : ")
    assert P.style_meta(None, "") == ("Other", "")


def test_choices_keep_every_name_as_the_value():
    values = [v for _, v in P.style_choices()]
    assert values == list(P.STYLES)
    labels = [l for l, _ in P.style_choices()]
    assert len(set(labels)) == len(labels), "two shown styles share a label"


def test_ticked_styles_come_first_and_survive_the_filters():
    names = list(P.STYLES)
    picked = [names[-1], names[len(names) // 2]]
    assert [v for _, v in P.style_choices(selected=picked)][:2] == picked
    # a search that matches nothing still lists the ticked styles
    assert [v for _, v in P.style_choices("zzz no such style zzz", "", picked)] == picked
    # unknown names (a preset from another install) are dropped, not listed
    assert [v for _, v in P.style_choices("zzz no such style zzz", "", ["nope"])] == []


def test_category_filter_and_search():
    cats = P.style_categories()
    assert sum(n for _, n in cats) == len(P.STYLES)
    for cat, n in cats:
        got = [v for _, v in P.style_choices(category=cat)]
        assert len(got) == n and all(P.style_meta(v)[0] == cat for v in got), cat
    # the search still matches the full name, prefix included
    name = next(iter(P.STYLES))
    assert name in [v for _, v in P.style_choices(name.lower())]


if __name__ == "__main__":
    for fn in (test_meta_strips_the_category_prefix,
               test_meta_falls_back_on_the_source_file,
               test_choices_keep_every_name_as_the_value,
               test_ticked_styles_come_first_and_survive_the_filters,
               test_category_filter_and_search):
        fn()
        print(f"OK {fn.__name__}")
    print("All style display tests passed.")
