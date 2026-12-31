"""review_holes turns a reviewer's calls into the exact inputs fix_holes.py needs.

A CUT verdict must reach fix_holes.py --veto unchanged, a FILL verdict must not, the
session must resume without re-asking, and the staged folder must be what --in-dir reads.
"""
import csv
import json
import numpy as np
import pytest
import tifffile
from vesuvius.scripts import fix_holes, review_holes


def _dataset(tmp_path):
    data, audit = tmp_path / "data", tmp_path / "audit"
    (data / "labels").mkdir(parents=True)
    (data / "images").mkdir()
    audit.mkdir()
    label = np.zeros((20, 40, 40), np.uint8)
    label[10] = 1
    label[10, 8:12, 8:12] = 0           # hole A
    label[10, 28:32, 28:32] = 0         # hole B
    mask = np.zeros_like(label)
    mask[10, 8:12, 8:12] = 1
    mask[10, 28:32, 28:32] = 1
    tifffile.imwrite(data / "labels" / "crop_1.tif", label)
    tifffile.imwrite(data / "images" / "crop_1.tif", np.random.default_rng(0).integers(0, 255, label.shape, np.uint8))
    tifffile.imwrite(audit / "crop_1.hole_mask.tif", mask)
    holes = [{"center_zyx": [10, 10, 10], "voxels": 16, "interior": False},
             {"center_zyx": [10, 30, 30], "voxels": 16, "interior": True}]
    (audit / "crop_1.json").write_text(json.dumps({"holes": holes}))
    with open(audit / "ranked.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rank", "crop", "reason"])
        w.writerow([1, "crop_1", "2 interior or unlocated holes"])
    return data, audit


def test_cut_reaches_veto_and_fill_does_not(tmp_path):
    data, audit = _dataset(tmp_path)
    out = tmp_path / "rev"
    answers = iter(["c", "f"])           # interior hole B asked first: CUT; then A: FILL
    seen = []

    def ask(png, prompt):
        assert png.exists()
        seen.append(prompt)
        return next(answers)

    v = review_holes.review(data, audit, out, ask)
    assert "zyx [10, 30, 30]" in seen[0] and "interior" in seen[0]
    assert {r["verdict"] for r in v.values()} == {"CUT", "FILL"}
    veto = fix_holes._load_veto(out / "veto.csv")
    assert veto == {"crop_1": [(10, 30, 30)]}
    # staged layout is what fix_holes reads; the vetoed hole stays open, the other is filled
    ok, msg = fix_holes._process_folder(
        out / "fix_in" / "crop_1", hole_mask_name="hole_mask.tif", label_glob="*_surf.tif", fg_value=1,
        ignore_value=None, suffix="t", methods=["2d_hole_fill"], closing_kernel=2, alpha=0.005, iters=1,
        mask_dilate=0, veto_centers=veto["crop_1"])
    assert ok and "[VETO] 1 hole" in msg
    fixed = tifffile.imread(out / "fix_in" / "crop_1" / "crop_1_surf_t.tif")
    assert fixed[10, 28:32, 28:32].sum() == 0 and fixed[10, 8:12, 8:12].sum() == 16


def test_resume_skips_answered_holes_and_quit_keeps_them(tmp_path):
    data, audit = _dataset(tmp_path)
    out = tmp_path / "rev"
    review_holes.review(data, audit, out, lambda png, p: "u")      # first session: both UNCLEAR
    # second session must ask nothing
    review_holes.review(data, audit, out, lambda png, p: (_ for _ in ()).throw(AssertionError("re-asked")))
    rows = list(csv.DictReader(open(out / "verdicts.csv")))
    assert [r["verdict"] for r in rows] == ["UNCLEAR", "UNCLEAR"]
    assert open(out / "veto.csv").read().strip() == "crop,center_zyx"

    out2 = tmp_path / "rev2"
    answers = iter(["c", "q"])
    review_holes.review(data, audit, out2, lambda png, p: next(answers))
    assert fix_holes._load_veto(out2 / "veto.csv") == {"crop_1": [(10, 30, 30)]}
    assert (out2 / "fix_in" / "crop_1" / "hole_mask.tif").exists()


def test_stage_only_lays_out_what_hole_viewer_reads(tmp_path):
    """--stage-only must give hole_viewer.py the CT, the hole list and the rank order,
    on top of the fix_holes.py layout, without asking a single question."""
    data, audit = _dataset(tmp_path)
    out = tmp_path / "rev"
    review_holes.main(["--data", str(data), "--audit", str(audit), "--out", str(out), "--stage-only", "--limit", "5"])
    d = out / "fix_in" / "crop_1"
    assert (d / "crop_1_surf.tif").exists() and (d / "hole_mask.tif").exists()
    assert tifffile.imread(d / "crop_1_img.tif").shape == (20, 40, 40)
    holes = json.loads((d / "holes.json").read_text())
    assert [h["center_zyx"] for h in holes] == [[10, 30, 30], [10, 10, 10]]   # interior first
    assert (out / "fix_in" / "order.txt").read_text().split() == ["crop_1"]
    assert not (out / "verdicts.csv").exists()
    # a second staging run must not duplicate the order entry
    review_holes.stage_ranked(data, audit, out)
    assert (out / "fix_in" / "order.txt").read_text().split() == ["crop_1"]


def test_veto_from_verdicts_uses_only_cut_rows(tmp_path):
    """fix_holes.py --veto verdicts.csv must protect the CUT holes and nothing else."""
    data, audit = _dataset(tmp_path)
    out = tmp_path / "rev"
    answers = iter(["c", "f"])
    review_holes.review(data, audit, out, lambda png, p: next(answers))
    assert fix_holes._load_veto(out / "verdicts.csv") == {"crop_1": [(10, 30, 30)]}


def test_stale_veto_beside_verdicts_stops_the_repair(tmp_path):
    """A session killed after verdicts.csv but before veto.csv leaves a CUT missing from
    veto.csv; repairing from that file would fill a hole the reviewer said is real."""
    data, audit = _dataset(tmp_path)
    out = tmp_path / "rev"
    answers = iter(["c", "f"])
    review_holes.review(data, audit, out, lambda png, p: next(answers))
    (out / "veto.csv").write_text("crop,center_zyx\n")          # the CUT never reached it
    with pytest.raises(SystemExit, match="does not match"):
        fix_holes._load_veto(out / "veto.csv")
    # a matching veto.csv beside it is still accepted
    review_holes.write_outputs(out, review_holes.load_verdicts(out / "verdicts.csv"))
    assert fix_holes._load_veto(out / "veto.csv") == {"crop_1": [(10, 30, 30)]}


def test_standalone_two_column_veto_still_works(tmp_path):
    """The audit's errata list has no verdicts.csv beside it and must keep working."""
    p = tmp_path / "errata.csv"
    p.write_text('crop,center_zyx\ncrop_1,"[10, 30, 30]"\ncrop_2,"[1, 2, 3]"\n')
    assert fix_holes._load_veto(p) == {"crop_1": [(10, 30, 30)], "crop_2": [(1, 2, 3)]}


def test_errata_veto_uses_only_cut_rows(tmp_path):
    """The audit's errata.csv records FILL and UNCLEAR holes too (human_verdict column);
    vetoing those would leave label gaps open that the reviewer said to fill."""
    p = tmp_path / "errata.csv"
    p.write_text('crop,center_zyx,voxels,human_verdict,note\n'
                 'crop_1,"[10, 30, 30]",12,FILL,gap\n'
                 'crop_1,"[4, 5, 6]",9,CUT,two sheets\n'
                 'crop_2,"[1, 2, 3]",7,UNCLEAR,\n')
    assert fix_holes._load_veto(p) == {"crop_1": [(4, 5, 6)]}


def test_named_list_beside_unrelated_verdicts_is_accepted(tmp_path):
    """Only review_holes.py's own veto.csv is checked against the verdicts.csv beside it;
    a hand-made list in the same folder is the user's choice and must load as written."""
    data, audit = _dataset(tmp_path)
    out = tmp_path / "rev"
    answers = iter(["c", "f"])
    review_holes.review(data, audit, out, lambda png, p: next(answers))
    p = out / "keep_open.csv"
    p.write_text('crop,center_zyx\ncrop_9,"[1, 2, 3]"\n')
    assert fix_holes._load_veto(p) == {"crop_9": [(1, 2, 3)]}


def test_killed_session_keeps_every_verdict_with_its_staged_crop(tmp_path):
    """A session killed between the verdict and the staging copy used to leave a veto
    with no fix_in folder; the next session must restore it before asking anything."""
    data, audit = _dataset(tmp_path)
    out = tmp_path / "rev"
    answers = iter(["c", "q"])
    review_holes.review(data, audit, out, lambda png, p: next(answers))
    staged = out / "fix_in" / "crop_1"
    assert (staged / "hole_mask.tif").exists()      # staged at the first verdict, not at crop end
    import shutil
    shutil.rmtree(staged)                            # simulate the old gap
    (out / ".staging" / "crop_1").mkdir(parents=True)   # and a partial copy left by a kill
    (out / ".staging" / "crop_1" / "junk").write_text("x")
    answers = iter(["s"])
    review_holes.review(data, audit, out, lambda png, p: next(answers))
    assert sorted(p.name for p in staged.iterdir()) == ["crop_1_img.tif", "crop_1_surf.tif", "hole_mask.tif", "holes.json"]
    assert fix_holes._load_veto(out / "veto.csv") == {"crop_1": [(10, 30, 30)]}
