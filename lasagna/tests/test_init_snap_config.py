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

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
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


@unittest.skipUnless(
	HAS_OPTIMIZER_DEPS,
	"needs torch and the compiled vc_reader extension to import fit",
)
class InitSnapModelInitOverrideTest(unittest.TestCase):
	"""`init_snap.json`'s shell-dir-crop default applies only to `model-init=seed`.

	`fit.py` rejects `init-mode=shell-dir-crop` with any other `model-init`. The
	preset's shell-crop default must therefore not stop `--model-init ext` or
	`--model-init model` runs, which reach the volume read on main. These tests go
	through `fit._build_parser()` and `fit.main`, the production argument path.
	"""

	INIT_MODE_ERROR = "init-mode=shell-dir-crop requires args.model-init=seed"

	@classmethod
	def setUpClass(cls) -> None:
		try:
			import fit
		except ImportError as exc:
			raise unittest.SkipTest(f"importing fit needs a full villa install: {exc}")
		cls.fit = fit

	def _parse(self, cfg_path: Path, extra: list[str]):
		fit = self.fit
		return fit._parse_args_with_cfg(
			fit._build_parser(), fit.cli_json.merge_cfgs([str(cfg_path)]), extra
		)

	def _main_error(self, argv: list[str]) -> str:
		# The manifest does not exist, so a run that gets past the init-mode check
		# stops at the volume read, which names the missing `.lasagna.json`.
		with self.assertRaises(ValueError) as ctx:
			self.fit.main([*argv, "--input", "missing.json", "--device", "cpu"])
		return str(ctx.exception)

	def _write_cfg(self, args: dict) -> Path:
		tmp = tempfile.TemporaryDirectory()
		self.addCleanup(tmp.cleanup)
		path = Path(tmp.name) / "cfg.json"
		path.write_text(json.dumps({"args": args}), encoding="utf-8")
		return path

	def test_default_preset_is_seed_with_shell_dir_crop(self) -> None:
		args = self._parse(CONFIG, [])
		self.assertEqual(args.model_init, "seed")
		self.assertEqual(args.init_mode, "shell-dir-crop")
		self.assertIn(".lasagna.json", self._main_error([str(CONFIG)]))

	def test_model_init_ext_gets_past_the_init_mode_check(self) -> None:
		argv = ["--model-init", "ext", "--tifxyz-init", "surf_tifxyz"]
		args = self._parse(CONFIG, argv)
		self.assertEqual(args.model_init, "ext")
		self.assertEqual(args.tifxyz_init, "surf_tifxyz")
		self.assertEqual(args.init_mode, "cylinder_seed")
		msg = self._main_error([str(CONFIG), *argv])
		self.assertNotIn(self.INIT_MODE_ERROR, msg)
		self.assertIn(".lasagna.json", msg)

	def test_model_init_model_gets_past_the_init_mode_check(self) -> None:
		argv = ["--model-init", "model", "--model-input", "model.pt"]
		args = self._parse(CONFIG, argv)
		self.assertEqual(args.model_init, "model")
		self.assertEqual(args.model_input, "model.pt")
		self.assertEqual(args.init_mode, "cylinder_seed")
		msg = self._main_error([str(CONFIG), *argv])
		self.assertNotIn(self.INIT_MODE_ERROR, msg)
		self.assertIn(".lasagna.json", msg)

	def test_explicit_cli_init_mode_still_requires_seed(self) -> None:
		argv = ["--model-init", "ext", "--tifxyz-init", "surf_tifxyz", "--init-mode", "shell-dir-crop"]
		self.assertEqual(self._parse(CONFIG, argv).init_mode, "shell-dir-crop")
		self.assertIn(self.INIT_MODE_ERROR, self._main_error([str(CONFIG), *argv]))

	def test_config_that_sets_both_model_init_ext_and_shell_dir_crop_still_fails(self) -> None:
		cfg = self._write_cfg({"model-init": "ext", "init-mode": "shell-dir-crop", "tifxyz-init": "surf_tifxyz"})
		self.assertIn(self.INIT_MODE_ERROR, self._main_error([str(cfg)]))

	def _write_named_cfg(self, name: str, args: dict) -> Path:
		tmp = tempfile.TemporaryDirectory()
		self.addCleanup(tmp.cleanup)
		path = Path(tmp.name) / name
		path.write_text(json.dumps({"args": args}), encoding="utf-8")
		return path

	def test_layered_json_ext_source_gets_past_the_init_mode_check(self) -> None:
		override = self._write_named_cfg("override.json", {"model-init": "ext", "tifxyz-init": "surf_tifxyz"})
		msg = self._main_error([str(CONFIG), str(override)])
		self.assertNotIn(self.INIT_MODE_ERROR, msg)
		self.assertIn(".lasagna.json", msg)

	def test_layered_json_model_source_gets_past_the_init_mode_check(self) -> None:
		override = self._write_named_cfg("override.json", {"model-init": "model", "model-input": "model.pt"})
		msg = self._main_error([str(CONFIG), str(override)])
		self.assertNotIn(self.INIT_MODE_ERROR, msg)
		self.assertIn(".lasagna.json", msg)

	def test_layered_json_override_keeps_seed_start_working(self) -> None:
		override = self._write_named_cfg("override.json", {"mesh-step": 25.0})
		self.assertIn(".lasagna.json", self._main_error([str(CONFIG), str(override)]))

	def test_layered_json_that_sets_ext_and_shell_dir_crop_together_still_fails(self) -> None:
		override = self._write_named_cfg(
			"override.json",
			{"model-init": "ext", "init-mode": "shell-dir-crop", "tifxyz-init": "surf_tifxyz"},
		)
		self.assertIn(self.INIT_MODE_ERROR, self._main_error([str(CONFIG), str(override)]))

	def test_layered_json_that_sets_shell_dir_crop_after_the_source_still_fails(self) -> None:
		source = self._write_named_cfg("source.json", {"model-init": "ext", "tifxyz-init": "surf_tifxyz"})
		crop = self._write_named_cfg("crop.json", {"init-mode": "shell-dir-crop"})
		self.assertIn(self.INIT_MODE_ERROR, self._main_error([str(CONFIG), str(source), str(crop)]))

	def test_layered_json_source_override_with_cli_shell_dir_crop_still_fails(self) -> None:
		override = self._write_named_cfg("override.json", {"model-init": "ext", "tifxyz-init": "surf_tifxyz"})
		argv = [str(CONFIG), str(override), "--init-mode", "shell-dir-crop"]
		self.assertIn(self.INIT_MODE_ERROR, self._main_error(argv))

	def _main_output(self, argv: list[str]) -> tuple[str, str]:
		# `fit.main` prints the parsed model config before it reads the volume, so
		# the init mode a run would use shows up in the captured output.
		out = io.StringIO()
		with contextlib.redirect_stdout(out):
			msg = self._main_error(argv)
		return msg, out.getvalue()

	def test_cli_seed_override_keeps_the_configured_shell_mode(self) -> None:
		init_json = Path(ROOT) / "configs" / "init.json"
		override = self._write_named_cfg("override.json", {"model-init": "ext"})
		argv = [str(init_json), str(CONFIG), str(override), "--model-init", "seed"]
		msg, out = self._main_output(argv)
		self.assertNotIn(self.INIT_MODE_ERROR, msg)
		self.assertIn(".lasagna.json", msg)
		self.assertIn("init_mode='shell-dir-crop'", out)
		self.assertNotIn("init_mode='cylinder_seed'", out)

	def test_cli_ext_override_still_drops_the_default_over_layered_json(self) -> None:
		override = self._write_named_cfg("override.json", {"model-init": "ext", "tifxyz-init": "surf_tifxyz"})
		argv = [str(CONFIG), str(override), "--model-init", "ext"]
		msg, out = self._main_output(argv)
		self.assertNotIn(self.INIT_MODE_ERROR, msg)
		self.assertIn("init_mode='cylinder_seed'", out)

	def test_later_json_seed_after_a_source_override_keeps_the_shell_mode(self) -> None:
		source = self._write_named_cfg("source.json", {"model-init": "ext", "tifxyz-init": "surf_tifxyz"})
		back = self._write_named_cfg("back.json", {"model-init": "seed"})
		msg, out = self._main_output([str(CONFIG), str(source), str(back)])
		self.assertNotIn(self.INIT_MODE_ERROR, msg)
		self.assertIn("init_mode='shell-dir-crop'", out)

	def test_repeating_a_source_keeps_an_explicit_shell_mode_pairing_invalid(self) -> None:
		paired = self._write_named_cfg(
			"paired.json",
			{"model-init": "ext", "init-mode": "shell-dir-crop", "tifxyz-init": "surf_tifxyz"},
		)
		repeat = self._write_named_cfg("repeat.json", {"model-init": "ext", "tifxyz-init": "surf_tifxyz"})
		self.assertIn(self.INIT_MODE_ERROR, self._main_error([str(CONFIG), str(paired), str(repeat)]))

	def test_explicit_shell_mode_pairing_with_cli_source_override_still_fails(self) -> None:
		paired = self._write_named_cfg(
			"paired.json",
			{"model-init": "ext", "init-mode": "shell-dir-crop", "tifxyz-init": "surf_tifxyz"},
		)
		argv = [str(CONFIG), str(paired), "--model-init", "ext"]
		self.assertIn(self.INIT_MODE_ERROR, self._main_error(argv))

	def _parse_layers(self, cfg_paths: list[Path], extra: list[str] | None = None):
		# The same calls `fit.main` makes to resolve its arguments.
		fit = self.fit
		paths = [str(p) for p in cfg_paths]
		return fit._parse_args_with_cfg(
			fit._build_parser(),
			fit.cli_json.merge_cfgs(paths),
			extra or [],
			fit._init_mode_set_while_seed(paths),
		)

	def test_mixed_spelling_source_override_last_layer_wins(self) -> None:
		# `model_init` and `model-init` name one argument. The last layer selects
		# an external surface, so the run starts from it, as on the merge base.
		seed = self._write_named_cfg("seed.json", {"model_init": "seed"})
		ext = self._write_named_cfg("ext.json", {"model-init": "ext", "tifxyz-init": "surf_tifxyz"})
		args = self._parse_layers([CONFIG, seed, ext])
		self.assertEqual(args.model_init, "ext")
		self.assertEqual(args.tifxyz_init, "surf_tifxyz")
		self.assertEqual(args.init_mode, "cylinder_seed")
		msg, out = self._main_output([str(CONFIG), str(seed), str(ext)])
		self.assertNotIn(self.INIT_MODE_ERROR, msg)
		self.assertIn(".lasagna.json", msg)
		self.assertIn("init_mode='cylinder_seed'", out)

	def test_mixed_spelling_surface_selector_replaces_an_earlier_reference(self) -> None:
		# A layer pins surface A by full reference; a later layer selects surface B
		# under the other spelling. The parsed argument must be B's selector alone.
		ref_a = {"store": "store-a", "generation": "gen-1", "object": "surface-a", "version": "ver-1"}
		sel_b = {"type": "surface", "uuid": "surface-b"}
		pinned = self._write_named_cfg("pinned.json", {"model-init": "ext", "tifxyz-init": ref_a})
		select = self._write_named_cfg("select.json", {"tifxyz_init": sel_b})
		args = self._parse_layers([CONFIG, pinned, select])
		self.assertEqual(args.model_init, "ext")
		self.assertEqual(args.tifxyz_init, sel_b)
		self.assertEqual(args.init_mode, "cylinder_seed")

	def test_mixed_spelling_seed_after_a_source_keeps_the_shell_mode(self) -> None:
		ext = self._write_named_cfg("ext.json", {"model_init": "ext", "tifxyz_init": "surf_tifxyz"})
		seed = self._write_named_cfg("seed.json", {"model-init": "seed", "tifxyz-init": None})
		args = self._parse_layers([CONFIG, ext, seed])
		self.assertEqual(args.model_init, "seed")
		self.assertIsNone(args.tifxyz_init)
		self.assertEqual(args.init_mode, "shell-dir-crop")
		msg, out = self._main_output([str(CONFIG), str(ext), str(seed)])
		self.assertNotIn(self.INIT_MODE_ERROR, msg)
		self.assertIn("init_mode='shell-dir-crop'", out)


if __name__ == "__main__":
	unittest.main()
