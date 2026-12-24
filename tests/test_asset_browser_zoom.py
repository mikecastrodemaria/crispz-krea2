"""The Asset Browser's viewer zooms to 1:1, and keeps the promise its cursor makes.

The grid cells carry `cursor: zoom-in`. For a long time the viewer behind them only ever
showed the image scaled to fit, so on a 2000x2000 render the cursor promised a zoom that
never came -- the same gap the render gallery's lightbox closed.

These checks are on the SPA's own source (ASSET_BROWSER_HTML is a plain string, cz_assets
imports nothing), so they cost nothing and need no browser. Each one stands for a trap the
implementation had to avoid:

  - a flex-centred child that overflows puts its own top-left out of reach of the
    scrollbars, so the zoomed image is centred with margin:auto and the flex centring is
    dropped;
  - the click that zooms has to stop propagating, or the viewer's own backdrop handler
    closes it instead;
  - open() has to reset the zoom, or the arrows land on the next image at 1:1;
  - Escape deflates before it closes.

Run:  .venv/Scripts/python tests/test_asset_browser_zoom.py
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cz_assets import ASSET_BROWSER_HTML as SPA  # noqa: E402


def _rule(selector):
    """The body of the first CSS rule for `selector` in the SPA."""
    m = re.search(re.escape(selector) + r"\s*\{([^}]*)\}", SPA)
    assert m, "no CSS rule for %r in the Asset Browser" % selector
    return m.group(1)


def test_the_cells_still_promise_a_zoom():
    assert "zoom-in" in _rule(".cell"), "the grid cell lost its zoom-in cursor"


def test_the_viewer_can_deliver_it():
    """A `.zoom` state that lifts the fit caps. Without it the cursor lies."""
    r = _rule("#lbimg.zoom img")
    assert "max-width:none" in r.replace(" ", ""), "the 1:1 state still caps the width"
    assert "max-height:none" in r.replace(" ", ""), "the 1:1 state still caps the height"


def test_the_zoomed_image_is_reachable():
    """The flexbox trap: centred with align/justify, the overflow is unreachable."""
    box = _rule("#lbimg.zoom").replace(" ", "")
    img = _rule("#lbimg.zoom img").replace(" ", "")
    assert "overflow:auto" in box, "the zoomed box does not scroll"
    assert "margin:auto" in img, "the zoomed image is not centred by margin:auto"
    for prop in ("align-items:initial", "justify-content:initial"):
        assert prop in box, "the flex centring is still on in zoom mode (%s missing)" % prop


def test_opening_an_image_resets_the_zoom():
    m = re.search(r"function open\(i\)\{.*?\n(?=function )", SPA, re.S)
    assert m, "open(i) not found in the SPA"
    assert "classList.remove('zoom')" in m.group(0), \
        "open() does not reset the zoom: the arrows would land zoomed on the next image"


def test_the_zoom_click_does_not_close_the_viewer():
    m = re.search(r"big\.onclick\s*=\s*function\s*\(ev\)\{(.*?)\};", SPA, re.S)
    assert m, "no click handler on the viewer's image"
    assert "stopPropagation" in m.group(1), \
        "the zoom click bubbles to the backdrop handler, which closes the viewer"
    assert "classList.toggle('zoom')" in m.group(1), "the click does not toggle the zoom"


def test_escape_deflates_before_it_closes():
    m = re.search(r"if\(ev\.key==='Escape'\)\{(.*?)close\(\);\}", SPA, re.S)
    assert m, "Escape no longer goes through the zoom state"
    assert "remove('zoom')" in m.group(1), "Escape closes straight away instead of unzooming"


if __name__ == "__main__":
    for fn in (test_the_cells_still_promise_a_zoom,
               test_the_viewer_can_deliver_it,
               test_the_zoomed_image_is_reachable,
               test_opening_an_image_resets_the_zoom,
               test_the_zoom_click_does_not_close_the_viewer,
               test_escape_deflates_before_it_closes):
        fn()
        print("OK %s" % fn.__name__)
    print("All Asset Browser zoom tests passed.")
