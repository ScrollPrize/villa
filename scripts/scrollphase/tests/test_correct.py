import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from test_volume import layered

from scrollphase.correct import parser, resolve, template
from scrollphase.volume import build_parser, read_run
from scrollphase.voxel_io import read_nrrd


def call(p, *args):
    options = p().parse_args(list(map(str, args)))
    return options.fn(options)


class TestCorrections(unittest.TestCase):
    def run_action(self, region):
        with TemporaryDirectory() as d:
            root = Path(d)
            ct = root / "test.npy"
            t = root / "trace"
            out = root / "proposal"
            rules = root / "result.json"
            np.save(ct, layered())
            opts = ["--refine-paris4"] if region else []
            call(
                build_parser,
                "trace",
                ct,
                t,
                "--voxel-um",
                7.91,
                "--volume-id",
                "sample",
                *opts,
            )
            info = call(parser, "template", t, rules)
            meta, data, labels, _ = read_run(t)
            rec = json.loads(rules.read_text())
            self.assertEqual(info["basis"], template(data)["basis"])
            with self.assertRaisesRegex(ValueError, "equations"):
                resolve(data, rec)
            anchor = data.get("parent", data)["anchor"]
            rank = data["rank"][data["group"]] if region else data["rank"]
            low = int(np.flatnonzero((rank < 0) & (~data["extrapolated"]))[0])
            alt = int(rank[low] + 1)
            rec["equations"] = [
                dict(a=low, b=anchor, delta=alt),
                dict(a=low, b=None, delta=alt),
            ]
            rules.write_text(json.dumps(rec))
            bad = dict(rec, ct="bad")
            with self.assertRaisesRegex(ValueError, "different reconstruction"):
                resolve(data, bad)
            q = call(parser, "apply", t, ct, rules, out)
            self.assertGreater(q["changed_voxels"], 0)
            self.assertGreater(q["new_cost"], q["initial_cost"])
            result = call(parser, "check", t, ct, out)
            self.assertEqual(result, dict(q, verified=True))
            new, org = read_nrrd(out / "labels.nrrd")
            change, _ = read_nrrd(out / "changed.nrrd")
            self.assertEqual(org, data["origin"])
            self.assertEqual(int(change.sum()), q["changed_voxels"])
            np.testing.assert_array_equal(new > 0, labels > 0)
            np.testing.assert_array_equal(labels, read_nrrd(t / "labels.nrrd")[0])
            with self.assertRaises(FileExistsError):
                call(parser, "apply", t, ct, rules, out)
            rec["equations"].append(dict(a=low, b=None, delta=alt - 1))
            rules.write_text(json.dumps(rec))
            with self.assertRaisesRegex(ValueError, "conflict"):
                call(parser, "apply", t, ct, rules, root / "failed")
            self.assertFalse((root / "failed").exists())
            (out / "changed.nrrd").write_text("wrong")
            with self.assertRaisesRegex(ValueError, "changed correction"):
                call(parser, "check", t, ct, out)

    def test_grouped(self):
        self.run_action(True)

    def test_base(self):
        self.run_action(False)


if __name__ == "__main__":
    unittest.main()
