"""`init_snap.json` must carry the `model-init` and `init-mode` that `fit.py` needs.

Since #900, `--init-mode` defaults to `cylinder_seed`. `fit.py` reads `model-init`
from the config's merged args (default `seed`) and passes
`init_mode=model_cfg.init_mode` to `optimizer.load_stages_cfg` for that default.
A seed config without an `init-mode` is therefore validated as a cylinder seed
and needs a `cyl_init` stage.

#900 added `model-init`/`init-mode` to `init.json` but not to `init_snap.json`,
whose init/opt/snap stages have no cylinder roles, so `fit.py` (and the VC3D
Lasagna panel, which passes no init-mode) stops at load with
`ValueError: stages_json: cylinder_seed missing required stage role(s): ['cyl_init']`.

`optimizer.load_stages_cfg` alone does not show this when called with its
defaults: with no `init-mode` key it passes `init_mode=None` and skips the role
check. The tests below follow the path `fit.py` takes, including argparse's
`cylinder_seed` default, instead of calling the loader with its defaults.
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

CONFIG = Path(ROOT) / "configs" / "init_snap.json"


def _importable(name: str) -> bool:
	if name in sys.modules:
		return True
	try:
		return importlib.util.find_spec(name) is not None
	except (ImportError, ValueError):
		return False


# `optimizer` imports torch and the compiled `vc_reader.reader` extension, so the
# load test only runs where a real villa install has both. A checkout without
# them skips it instead of erroring, the same handling `test_flow_snap_configs.py`
# gives that import.
HAS_OPTIMIZER_DEPS = all(_importable(name) for name in ("torch", "numpy", "vc_reader.reader"))


def _fit_init_mode(args: dict) -> str | None:
	"""The `init_mode` `fit.py` passes to `load_stages_cfg` for this config's args."""
	model_init = str(args.get("model-init", "seed")).strip().lower()
	if model_init != "seed":
		return None
	# cli_model.py: --init-mode defaults to cylinder_seed when the key is absent.
	return str(args.get("init-mode", "cylinder_seed")).strip().lower()


class InitSnapConfigTest(unittest.TestCase):
	def _read(self) -> dict:
		return json.loads(CONFIG.read_text(encoding="utf-8"))

	def test_init_snap_sets_model_init_seed_and_init_mode_shell_dir_crop(self) -> None:
		args = self._read().get("args") or {}
		self.assertIn("model-init", args)
		self.assertIn("init-mode", args)
		self.assertEqual(str(args["model-init"]).strip().lower(), "seed")
		self.assertEqual(str(args["init-mode"]).strip().lower(), "shell-dir-crop")
		# fit.py therefore does not validate this config as a cylinder seed.
		self.assertEqual(_fit_init_mode(args), "shell-dir-crop")

	@unittest.skipUnless(
		HAS_OPTIMIZER_DEPS,
		"needs torch and the compiled vc_reader extension to import optimizer",
	)
	def test_init_snap_loads_the_way_fit_does(self) -> None:
		try:
			import optimizer
		except ImportError as exc:
			self.skipTest(f"importing optimizer needs a full villa install: {exc}")

		cfg = self._read()
		args = dict(cfg.get("args") or {})
		# fit.py merges `args` into the CLI namespace and drops the block
		# before loading the stages.
		init_mode = _fit_init_mode(args)
		cfg.pop("args", None)
		self.assertTrue(optimizer.load_stages_cfg(cfg, init_mode=init_mode))


if __name__ == "__main__":
	unittest.main()
