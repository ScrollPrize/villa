"""Offline Chromium checks on simulated sheets only. Requires Playwright and Chromium."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import argparse
import json
import os
import shutil
import struct

from playwright.sync_api import sync_playwright
from .demo import run


def require(ok, message):
    if not ok:
        raise ValueError(message)


def test(page, html, spec, width, height, dpi, sites=None):
    errors, requests = [], []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.on("request", lambda request: requests.append(request.url))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.set_content(html, wait_until="load")
    page.wait_for_selector("#where:not(:empty)", timeout=8000)
    page.wait_for_function("document.getElementById('map').width > 300")
    require(not requests and not errors, (requests, errors))
    require("simulated sheets" in page.inner_text(".kicker").casefold(), "demo identification")
    require(page.evaluate("document.documentElement.scrollWidth") <= width, "horizontal scroll")
    m = page.locator("#map")
    box = m.bounding_box()
    require(abs(float(page.get_attribute("#map", "width")) -
                box["width"] * min(dpi, 3)) <= 1, "pixel scale")
    for method, view in spec["windows"].items():
        page.select_option("#method", method)
        require(int(page.input_value("#row")) == view["row"] and
                int(page.input_value("#column")) == view["column"], method)
        require(page.inner_text("#cover") == str(view["seen"]) + " / 81 in scope",
                "wrong coverage")
    page.select_option("#method", "return")
    q = spec["windows"]["return"]
    m.press("ArrowDown")
    require(int(page.input_value("#row")) == q["row"] + 1, "keyboard")
    m.press("Home")
    require(int(page.input_value("#row")) == q["row"], "reset")
    activate = m.tap if width < 850 else m.click
    activate(position={"x": box["width"] * 0.25, "y": box["height"] * 0.75})
    require((page.input_value("#row"), page.input_value("#column")) == ("84", "44"), "map hit")
    page.click("#home")
    for name, control in (("horizontal", "column"), ("vertical", "row")):
        part = page.locator("#" + name)
        area = part.bounding_box()
        part.click(position={"x": area["width"] * 0.5, "y": 20})
        require(page.input_value("#" + control) == "64", "section hit")
    page.evaluate("document.getElementById('home').click()")
    if page.is_enabled("#alternative"):
        page.uncheck("#alternative")
        page.check("#alternative")
    page.uncheck("#base")
    page.check("#base")
    with page.expect_download() as waiting:
        page.click("#save")
    saved = waiting.value
    prefix = saved.path().read_bytes()[:24]
    require(prefix[:8] == bytes.fromhex("89504e470d0a1a0a") and
            struct.unpack(">II", prefix[16:]) == (1880, 1060), "export")
    saved.delete()
    if sites is not None:
        from . import walk_ui
        walk_ui.verify(page, sites, width)
    require(not errors and not requests, (errors, requests))
    print("passed", width, height, dpi, "six choices, key, tap, sections, layers, PNG, offline")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--screenshot", type=Path)
    p.add_argument("--walk", action="store_true")
    args = p.parse_args()
    if args.screenshot and args.screenshot.exists():
        raise FileExistsError(args.screenshot)
    with TemporaryDirectory() as sim:
        folder = run(Path(sim) / "demo")
        sites = None
        if args.walk:
            from . import walk_ui
            html, spec, sites = walk_ui.prepare(folder)
        else:
            html = (folder / "review.html").read_bytes()
            spec = json.loads((folder / "review.json").read_bytes())
    with TemporaryDirectory() as tmp, patch.dict(os.environ):
        for k in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "TMPDIR"):
            os.environ[k] = tmp
        with sync_playwright() as w:
            browser = w.chromium.launch(
                executable_path=shutil.which("chromium"), headless=True,
                args=["--disable-gpu", "--disable-background-networking",
                      "--disable-breakpad", "--disable-default-apps",
                      "--disable-extensions", "--disable-component-update",
                      "--disk-cache-size=4096", "--media-cache-size=4096"])
            for width, height, dpi in [(1220, 1024, 1), (390, 844, 3), (320, 740, 2), (799, 914, 1.5)]:
                ctx = browser.new_context(offline=True, viewport={"width": width, "height": height},
                                          device_scale_factor=dpi, has_touch=width < 850,
                                          accept_downloads=True)
                pg = ctx.new_page()
                pg.set_default_timeout(10000)
                test(pg, html.decode("utf8"), spec, width, height, dpi, sites)
                if args.screenshot and width == 1220:
                    pg.screenshot(path=args.screenshot, type="jpeg", full_page=True, quality=88)
                ctx.close()
            browser.close()


if __name__ == "__main__":
    main()
