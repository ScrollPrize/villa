"""Exercise a generated review document in an isolated offline Chromium instance."""

from pathlib import Path
from tempfile import TemporaryDirectory
from playwright.sync_api import sync_playwright
import os
import shutil
from unittest.mock import patch
from .viewer import demo, save
import hashlib
import argparse


def run(doc, out=None, real=False, expected=None):
    with TemporaryDirectory() as td, patch.dict(os.environ):
        for k in ["HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "TMPDIR"]:
            os.environ[k] = td
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=shutil.which("chromium"),
                headless=True,
                args=[
                    "--disable-gpu",
                    "--disable-background-networking",
                    "--disk-cache-size=4096",
                    "--media-cache-size=4096",
                    "--disable-extensions",
                    "--disable-breakpad",
                    "--disable-component-update",
                    "--disable-default-apps",
                ],
            )
            for i, (w, h, ratio) in enumerate(
                [(1400, 1040, 1), (390, 844, 3), (320, 790, 2), (800, 1030, 1.5)]
            ):
                ctx = browser.new_context(
                    offline=True,
                    viewport={"width": w, "height": h},
                    device_scale_factor=ratio,
                    has_touch=i > 0,
                    accept_downloads=True,
                )
                pg = ctx.new_page()
                errors = []
                net = []
                pg.on("pageerror", lambda err: errors.append(str(err)))
                pg.on(
                    "console",
                    lambda msg: errors.append(msg.text[:250])
                    if msg.type == "error"
                    else None,
                )
                pg.on(
                    "request",
                    lambda rq: net.append(rq.url[:60])
                    if not rq.url.startswith(("file:", "blob:"))
                    else None,
                )
                pg.set_content(doc.read_text(), wait_until="load")
                pg.evaluate(
                    "()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(()=>ok())))"
                )
                assert not errors, errors
                pg.locator("#siteTitle").wait_for()
                assert pg.locator("#mode").inner_text().lower() == (
                    "local ct" if real else "simulation"
                )
                config = pg.evaluate(
                    "()=>[data.n,marks.length,accepted,document.documentElement.scrollWidth,document.documentElement.clientWidth,m.width,m.clientWidth]"
                )
                n, k, valid, width, view, px, cw = config
                print(
                    w,
                    config,
                    pg.locator("#siteTitle").inner_text(),
                    pg.locator("#call").inner_text(),
                    flush=True,
                )
                assert width == view == w and abs(px - min(2, ratio) * cw) < 3
                if expected is not None:
                    assert k == expected
                if real:
                    assert "replayed" in pg.locator("#source").text_content()
                assert pg.evaluate(
                    '()=>!Array.from(document.querySelectorAll(".table span")).some(a=>a.scrollWidth>a.clientWidth+1)'
                ), "position table overflow"
                if out is not None and not real and i in (0, 1):
                    pg.screenshot(
                        path=out / ("overview.jpg" if i == 0 else "mobile.jpg"),
                        type="jpeg",
                        quality=92,
                        full_page=True,
                        scale="css",
                    )
                b = pg.locator("#map")

                def spot(ele, x, y):
                    rc = ele.bounding_box()
                    return {"x": x * rc["width"], "y": y * rc["height"]}

                (b.tap if i > 0 else b.click)(position=spot(b, 0.503, 0.503))
                assert pg.evaluate("()=>row===mid&&col===mid"), "map to row and column"
                b.focus()
                b.press("ArrowDown")
                assert pg.evaluate("()=>row===mid+1&&col===mid")
                pg.locator("#section").press("ArrowLeft")
                assert pg.evaluate("()=>row===mid+1&&col===mid-1")
                pg.locator("#col").press("Home")
                assert pg.evaluate("()=>col===0")
                pg.locator("#center").click()
                assert pg.evaluate("()=>row===mid&&col===mid")
                if k:
                    pg.locator("#next").click()
                    assert pg.evaluate("()=>flagged.has(pos)")
                    px = pg.evaluate("()=>pos")
                    pg.locator("#previous").click()
                    assert pg.evaluate("()=>flagged.has(pos)")
                    pg.locator("#next").click()
                    assert pg.evaluate("()=>pos") == px
                else:
                    assert pg.locator("#next").is_disabled()
                sec = pg.locator("#section")
                sec.click(position=spot(sec, 0.502, 0.51))
                assert pg.evaluate("()=>col===mid")

                def checkpix():
                    pg.evaluate(
                        "()=>new Promise(ok=>requestAnimationFrame(()=>requestAnimationFrame(()=>ok())))"
                    )
                    return pg.evaluate("()=>s.toDataURL().length")

                a = checkpix()
                pg.locator("#raw").check()
                if k:
                    assert a != checkpix()
                pg.locator("#raw").uncheck()
                assert checkpix() == a
                if not i:
                    with pg.expect_download() as evt:
                        pg.locator("#save").click()
                    blob = evt.value.path().read_bytes()
                    assert blob[:8] == b"\x89PNG\r\n\x1a\n" and len(blob) > 20000
                    print(
                        "PNG export", len(blob), hashlib.sha256(blob).hexdigest()[:12]
                    )
                    if out is not None and not real:
                        with (out / "export.png").open("xb") as f:
                            f.write(blob)
                pg.set_viewport_size({"width": 796, "height": 840})
                checkpix()
                assert pg.evaluate("()=>document.documentElement.scrollWidth===796")
                assert not errors and not net, (errors, net)
                ctx.close()
            browser.close()
            print("Offline review checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise ValueError("enable assertions for the UI checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    options = parser.parse_args()
    if options.output is not None:
        if options.output.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
            parser.error("keep generated files outside the source repository")
        options.output.mkdir()
    with TemporaryDirectory() as folder:
        simulation = Path(folder) / "demo.html"
        saved = save(demo(), simulation)
        print("Generated data", saved)
        run(simulation, options.output, expected=733)
