"""`offset_step.json` must let ext_offset move the surface off its start winding.

In `offset.json` station_n (0.1 x 10) outweighs ext_offset (0.001) a thousand to one,
so Offset fits mostly stay on the start winding (#2391). That weight is kept there because
it does better where windings are pressed close together; this guards the ratio in the
opt-in preset. The real check is the paired PHerc0139 fit in PR #2924.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
	sys.path.insert(0, ROOT)

CONFIG_PATH = Path(ROOT) / "configs" / "offset_step.json"
# ext_offset must be at least this share of station_n in every stage (0.1 measured to step one winding).
MIN_EXT_OFFSET_SHARE = 0.1


def _importable(name: str) -> bool:
	if name in sys.modules:
		return True
	try:
		return importlib.util.find_spec(name) is not None
	except (ImportError, ValueError):
		return False


HAS_OPTIMIZER_DEPS = all(_importable(name) for name in ("torch", "numpy", "vc_reader.reader"))


class OffsetConfigStepsTest(unittest.TestCase):
	def _read(self) -> dict:
		return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

	def _check(self, eff: dict) -> None:
		self.assertGreater(eff["ext_offset"], 0.0)
		self.assertGreaterEqual(
			eff["ext_offset"], MIN_EXT_OFFSET_SHARE * eff["station_n"],
			f"station_n {eff['station_n']} outweighs ext_offset {eff['ext_offset']}: Offset fits stay on the start winding",
		)
		self.assertEqual(eff["pred_dt"], 0.0)

	def test_ext_offset_is_not_outweighed_by_station_n(self) -> None:
		cfg = self._read()
		self.assertTrue(cfg["stages"])
		for stage in cfg["stages"]:
			with self.subTest(stage=stage["name"]):
				self._check({k: cfg["base"][k] * stage["w_fac"].get(k, 1.0) for k in ("ext_offset", "station_n", "pred_dt")})

	@unittest.skipUnless(HAS_OPTIMIZER_DEPS, "needs torch and the compiled vc_reader extension to import optimizer")
	def test_same_through_load_stages_cfg(self) -> None:
		import optimizer

		cfg = self._read()
		cfg.pop("args")
		stages = optimizer.load_stages_cfg(cfg, init_mode=None)
		self.assertTrue(stages)
		for stage in stages:
			with self.subTest(stage=stage.name):
				self._check(stage.global_opt.eff)


if __name__ == "__main__":
	unittest.main()
