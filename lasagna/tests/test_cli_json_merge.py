from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = os.path.dirname(os.path.dirname(__file__))
if ROOT not in sys.path:
	sys.path.insert(0, ROOT)

import cli_json  # noqa: E402


def _parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser()
	p.add_argument("--model-init", default="seed")
	p.add_argument("--tifxyz-init", default=None)
	p.add_argument("--mesh-step", type=float, default=100.0)
	return p


class MergeCfgsArgSpellingTest(unittest.TestCase):
	"""`model-init` and `model_init` name one argument, so the last layer wins."""

	def _write(self, name: str, cfg: dict) -> str:
		tmp = tempfile.TemporaryDirectory()
		self.addCleanup(tmp.cleanup)
		path = Path(tmp.name) / name
		path.write_text(json.dumps(cfg), encoding="utf-8")
		return str(path)

	def _parse(self, *cfgs: dict):
		paths = [self._write(f"c{i}.json", cfg) for i, cfg in enumerate(cfgs)]
		return cli_json.parse_args(_parser(), paths)

	def test_later_hyphen_key_overrides_earlier_underscore_key(self):
		args = self._parse(
			{"args": {"model-init": "seed"}},
			{"args": {"model_init": "seed"}},
			{"args": {"model-init": "ext"}},
		)
		self.assertEqual(args.model_init, "ext")

	def test_later_underscore_key_overrides_earlier_hyphen_key(self):
		args = self._parse(
			{"args": {"model_init": "ext"}},
			{"args": {"model-init": "model"}},
			{"args": {"model_init": "seed"}},
		)
		self.assertEqual(args.model_init, "seed")

	def test_leading_dashes_are_the_same_argument(self):
		args = self._parse({"args": {"--model-init": "ext"}}, {"args": {"model_init": "model"}})
		self.assertEqual(args.model_init, "model")

	def test_merged_args_keep_one_key_per_argument_spelled_as_last_set(self):
		merged = cli_json.merge_cfgs([
			self._write("a.json", {"args": {"model-init": "seed", "mesh-step": 50}}),
			self._write("b.json", {"args": {"model_init": "ext", "tifxyz_init": "surf"}}),
		])
		self.assertEqual(merged["args"], {"mesh-step": 50, "model_init": "ext", "tifxyz_init": "surf"})

	def test_other_args_and_stages_still_merge(self):
		merged = cli_json.merge_cfgs([
			self._write("a.json", {"args": {"mesh-step": 50}, "init": {"steps": 10, "lr": 1.0}}),
			self._write("b.json", {"args": {"model_init": "ext"}, "init": {"steps": 20}}),
		])
		self.assertEqual(merged["args"], {"mesh-step": 50, "model_init": "ext"})
		self.assertEqual(merged["init"], {"steps": 20, "lr": 1.0})

	def test_other_spelling_replaces_a_selector_whole(self):
		# A full stored-surface reference, then a later selector for another
		# surface under the other spelling: the selector must reach the reader
		# as written, with none of the earlier reference's keys.
		ref_a = {"store": "s", "generation": "g", "object": "surface-a", "version": "v"}
		sel_b = {"type": "surface", "uuid": "surface-b"}
		merged = cli_json.merge_cfgs([
			self._write("a.json", {"args": {"model-init": "ext", "tifxyz-init": ref_a}}),
			self._write("b.json", {"args": {"tifxyz_init": sel_b}}),
		])
		self.assertEqual(merged["args"], {"model-init": "ext", "tifxyz_init": sel_b})
		args = cli_json.parse_args(_parser(), [
			self._write("c.json", {"args": {"tifxyz-init": ref_a}}),
			self._write("d.json", {"args": {"tifxyz_init": sel_b}}),
		])
		self.assertEqual(args.tifxyz_init, sel_b)

	def test_same_spelling_nested_values_still_merge(self):
		merged = cli_json.merge_cfgs([
			self._write("a.json", {"args": {"init-grow": {"steps": 10, "lr": 1.0}}}),
			self._write("b.json", {"args": {"init-grow": {"steps": 20}}}),
		])
		self.assertEqual(merged["args"], {"init-grow": {"steps": 20, "lr": 1.0}})

	def test_same_spelling_in_every_layer_is_unchanged(self):
		args = self._parse({"args": {"model-init": "ext"}}, {"args": {"model-init": "seed"}})
		self.assertEqual(args.model_init, "seed")


if __name__ == "__main__":
	unittest.main()
