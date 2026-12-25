"""Check every listed navigation position in the simulated Chromium page."""

import csv
import json
from . import walk


def prepare(folder):
    raw = (folder / "review.json").read_bytes()
    out = folder.parent / "individual"
    walk.create(folder, out, walk.digest(raw))
    with (out / "sites.csv").open() as f:
        rows = list(csv.DictReader(f))
    return (out / "walk.html").read_bytes(), json.loads(raw), rows


def verify(page, rows, width):
    # Trace each actual button action, including the two endpoints.
    actual = page.evaluate("""() => {
      const byId = k => document.getElementById(k);
      const menu = byId("method"), trace=[];
      for (const option of menu.options) {
        menu.value = option.value;
        menu.dispatchEvent(new Event("change"));
        byId("start").click();
        if(!byId("prev").disabled)throw Error("first boundary");
        for(let k=1;k<=32;k++){
          trace.push({method:option.value,rank:byId("rank").textContent.slice(1),
            row:byId("row").value,column:byId("column").value,
            warning:byId("flag").textContent==="Yes"?"1":"0"});
          if(byId("now").textContent!=="Site "+k+" of 32")throw Error("wrong step");
          if(k===32&&!byId("next").disabled)throw Error("end");
          byId("next").click();
        }
      }
      return trace;
    }""")
    walk.check(rows == actual, "browser disagrees with exported CSV")
    page.select_option("#method", "return")
    button = page.locator("#start")
    button.tap() if width < 850 else button.click()
    plot = page.locator("#map")
    plot.press("PageDown")
    walk.check(page.inner_text("#rank") == "#2", "forward")
    plot.press("PageUp")
    walk.check(page.inner_text("#rank") == "#1", "back")
    page.click("#next")
    page.click("#prev")
    walk.check(page.inner_text("#rank") == "#1", "step controls")
    walk.check(page.evaluate("document.documentElement.scrollWidth") <= width, "overflow")
    print("walk", width, len(rows), "positions and flags, keyboard and reset passed")
