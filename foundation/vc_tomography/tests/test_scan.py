"""vc_tomography::calibration::Scan (vc_tomography/calibration/scan.hpp) through its bindings, on a small synthetic BLISS master
written the way BLISS / Lima write one: a virtual frame dataset per entry over the detector's files, the projections'
monitors in a frame-less companion entry, wrapped angles, two flat series. The expectations are the reference
conversion's rules (nxtomomill h52nx, nx2etf) written out with numpy."""
import os
from datetime import datetime, timezone

import numpy as np
import pytest

from vc_tomography import _core, bliss

h5py = pytest.importorskip("h5py")

ROWS, COLS = 4, 6


def _ms(iso):
    d = datetime.fromisoformat(iso).astimezone(timezone.utc).replace(tzinfo=None)
    return np.datetime64(d).astype("<M8[ms]")


def _spread(st, en, n):
    return np.linspace(_ms(st).astype(np.longdouble), _ms(en).astype(np.longdouble), num=n, dtype="<M8[ms]")


# entry, title, image_key, frames, start, end, current [mA] (measurement), machine current [mA] (scalar)
ENTRIES = [
    ("2.1", "dark images", 2, 3, "2025-05-10T10:00:00.100000+02:00", "2025-05-10T10:00:04.250300+02:00", [81.7, 81.71, 81.72, 81.7, 81.69], 81.7),
    ("3.1", "flat images 1", 1, 4, "2025-05-10T10:00:04.100000+02:00", "2025-05-10T10:00:09.700000+02:00", [81.5, 81.52, 81.49], 81.5),
    ("4.1", "projections 0 - 10", 0, 10, "2025-05-10T10:00:09.555555+02:00", "2025-05-10T10:00:30.123456+02:00", None, 81.3),
    ("4.2", "projections 0 - 10", 0, 0, "2025-05-10T10:00:09.555555+02:00", "2025-05-10T10:00:30.223456+02:00", [81.32, 81.3, 90.1, 89.9, 89.8, 89.7], 81.3),
    ("5.1", "flat images 10", 1, 4, "2025-05-10T10:00:30.100000+02:00", "2025-05-10T10:00:35.000000+02:00", [88.6, 88.65, 88.7, 88.6], 88.7),
]
ANGLES = np.array([340.0, 350.5, 1.25, 12.0, 23.5, 34.0, 45.0, 56.0, 67.5, 78.0])  # wraps after the second frame


def _write_scan(root, name, yrot_mm=1.5, angles_recorded=None, heights_mm=None, angles=ANGLES):
    """root/name/name_0001/name_0001.h5 with its detector files in scan000N/; returns the master's path.
    angles: the projections' angles, one projection each (default: ANGLES, the 10 of ENTRIES).
    angles_recorded: how many of the projections' angles the record holds (default: all).
    heights_mm: the height recorded at each projection (measurement/mrsz; default: none, the stage stood still)"""
    d = root / name / f"{name}_0001"
    d.mkdir(parents=True)
    master = d / f"{name}_0001.h5"
    with h5py.File(master, "w") as f:
        g = f.create_group("1.1")
        g["title"] = "tomo:helical"
        g["start_time"] = ENTRIES[0][4]
        g["end_time"] = ENTRIES[-1][5]
        g["sample/name"] = name
        tc = g.create_group("technique/tomoconfig")
        tc["detector"] = np.array([b"det3"], dtype=object)
        tc["rotation"] = np.array([b"mrsrot", b"srot"], dtype=object)
        tc["translation_z"] = np.array([b"mrsz", b"sz"], dtype=object)
        tc["translation_y"] = np.array([b"mryrot", b"yrot"], dtype=object)
        sc = g.create_group("technique/scan")
        for key, value, unit in (("energy", 116.0, "keV"), ("effective_propagation_distance", 1191.9883738942317, "mm"), ("exposure_time", 30.0, "ms"),
                                 ("latency_time", 3.0, "ms"), ("sample_pixel_size", 8.64, "um")):
            sc[key] = value
            sc[key].attrs["units"] = unit
        sc["scan_type"] = "CONTINUOUS"
        g["technique/optic/sample_pixel_size"] = 8.64
        g["technique/optic/sample_pixel_size"].attrs["units"] = "um"
        for k, (entry, title, key, n, st, en, cur, machine) in enumerate(ENTRIES):
            n = len(angles) if key == 0 and n else n
            e = f.create_group(entry)
            e["title"], e["start_time"], e["end_time"] = title, st, en
            e["technique/image_key"] = key
            e["instrument/machine/current"] = machine
            e["instrument/machine/current"].attrs["units"] = "mA"
            if cur is not None:
                e["measurement/current"] = np.array(cur)
                e["measurement/current"].attrs["units"] = "mA"
            e["instrument/positioners/yrot"] = yrot_mm
            e["instrument/positioners/yrot"].attrs["units"] = "mm"
            e["instrument/positioners/sz"] = 12.5
            e["instrument/positioners/sz"].attrs["units"] = "mm"
            if not n:
                continue
            sub = d / f"scan{k + 2:04d}"
            sub.mkdir()
            # the frames over two detector files, the second holding the entry's last frames
            split = n // 2
            layout = h5py.VirtualLayout(shape=(n, ROWS, COLS), dtype=np.uint16)
            for part, (a, b) in enumerate(((0, split), (split, n))):
                fn = sub / f"det3_{part:04d}.h5"
                with h5py.File(fn, "w") as lf:
                    lf.create_dataset("/entry_0000/instrument/det3/data", data=np.full((b - a + 1, ROWS, COLS), k, np.uint16))
                layout[a:b] = h5py.VirtualSource(f"scan{k + 2:04d}/det3_{part:04d}.h5", "/entry_0000/instrument/det3/data",
                                                 shape=(b - a + 1, ROWS, COLS))[1:]
            e.create_virtual_dataset(f"instrument/det3/image", layout)
            if key == 0:
                e["measurement/mrsrot"] = np.asarray(angles, np.float64)[:angles_recorded]
                e["measurement/mrsrot"].attrs["units"] = "deg"
                if heights_mm is not None:
                    e["measurement/mrsz"] = np.asarray(heights_mm, np.float64)
                    e["measurement/mrsz"].attrs["units"] = "mm"
                e["measurement/mrsrot_delta"] = np.full(n, -0.9)
                e["measurement/mrsrot_period"] = np.full(n, 1.0)
    return master


def _expected_current():
    """nxtomomill's ring current at every frame of the sequence, and the role of each frame"""
    known, frame_t, kinds = {}, [], []
    for entry, title, key, n, st, en, cur, machine in ENTRIES:
        if n:
            frame_t.append(_spread(st, en, n))
            kinds += [key] * n
        values = np.atleast_1d(np.asarray(cur if cur is not None else machine, np.float64)) * 1e-3
        times = [_ms(st)] if len(values) == 1 else _spread(st, en, len(values))
        known.update(zip(times, values))
    items = sorted(known.items())
    kt = np.array([k for k, _ in items], "datetime64[ns]").astype(np.float64)
    ft = np.concatenate(frame_t).astype("datetime64[ns]").astype(np.float64)
    return np.interp(ft, kt, [v for _, v in items]), np.array(kinds)


def test_monitor_epochs_override_overlapping_entry_times(tmp_path):
    master = _write_scan(tmp_path, "epoch_HA")
    with h5py.File(master, "r+") as f:
        f["4.1/measurement/epoch_trig"] = np.arange(10) + 100.5
        f["4.2/measurement/epoch"] = [100., 101., 103., 104., 109., 110.]
        f["5.1/measurement/epoch"] = [108., 109., 110., 111.]
    scan = bliss.open_scan(str(master))
    legacy = bliss.open_scan(str(master), monitor_epochs=False)
    current, kinds = _expected_current()
    np.testing.assert_array_equal(legacy.control_A, current[kinds == 0])
    expected = np.interp(np.arange(10) + 100.5, [100, 101, 103, 104, 109, 110], ENTRIES[3][6])
    np.testing.assert_allclose(scan.control_A, expected * .001, atol=1e-15)
    np.testing.assert_allclose(scan.flats_control_A[1], np.array(ENTRIES[4][6]) * .001, atol=1e-15)


def test_open_scan(tmp_path):
    master = _write_scan(tmp_path, "sample_HA")
    for path in (master, master.parent, master.parent.parent):   # the master, its scan directory, the directory above
        assert bliss.open_scan(str(path)).master == str(master)
    s = bliss.open_scan(str(master))
    assert s.name == "sample_HA_0001" and s.frame_shape == (ROWS, COLS) and s.dtype == "uint16" and s.detector == "det3"
    assert s.n_proj == 10 and len(s.darks) == 3 and [len(f) for f in s.flats] == [4, 4]
    assert list(s.entries) == ["2.1", "3.1", "4.1", "4.2", "5.1"] and s.entries["4.2"] == dict(role="proj", title="projections 0 - 10", n_frames=0)

    # the frames: two detector files per entry, the first frame of each file skipped by the mapping
    p = s.projections
    assert p.dataset == "/entry_0000/instrument/det3/data"
    assert [f.rsplit("/", 2)[-2:] for f in p.files] == [["scan0004", "det3_0000.h5"], ["scan0004", "det3_0001.h5"]]
    np.testing.assert_array_equal(p.file_index, [0] * 5 + [1] * 5)
    np.testing.assert_array_equal(p.frame_index, list(range(1, 6)) * 2)
    assert len(s.flats[1].files) == 4    # every flat series keeps the files of all flat frames
    frames = _core.RawReader(list(p.files), p.dataset, ROWS, COLS).read_frames(p.file_index, p.frame_index)
    assert (frames == 2).all()
    s.check_files()
    assert len(s.referenced_files()) == 8

    # angles, heights, ring current, the flats' angles
    np.testing.assert_array_equal(s.angles_deg, ANGLES)
    np.testing.assert_array_equal(s.unwrapped_angles_deg, np.unwrap(ANGLES, period=360))
    assert s.unwrapped_angles_deg[2] == 361.25
    np.testing.assert_array_equal(s.z_translation_m, np.full(10, 12.5 * 1e-3))
    current, kinds = _expected_current()
    assert np.array_equal(s.control_A, current[kinds == 0])     # bit for bit
    assert np.array_equal(s.darks_control_A, current[kinds == 2])
    flat = np.flatnonzero(kinds == 1)
    assert np.array_equal(s.flats_control_A[0], current[flat[:4]]) and np.array_equal(s.flats_control_A[1], current[flat[4:]])
    proj = np.flatnonzero(kinds == 0)
    np.testing.assert_array_equal(s.flats_unwrapped_angles_deg,
                                  [np.interp(0.5 * (r[0] + r[-1]), proj, s.unwrapped_angles_deg) for r in (flat[:4], flat[4:])])

    # scalars in SI
    assert s.pixel_size_m == 8.64 * 1e-6 and s.energy_kev == 116.0 and s.distance_m == 1191.9883738942317 * 1e-3
    assert s.y_translation_m == 1.5 * 1e-3 and s.estimated_cor_from_motor_pix == s.y_translation_m / s.pixel_size_m
    assert s.count_time_s == 30.0 * 1e-3 and s.exposure_arc == 0.9
    assert s.detector_pixel_size_m is None


def test_a_record_one_exposure_short_leaves_out_the_frame_it_does_not_describe(tmp_path):
    """A fly scan's record can end an exposure short of its frames (PHerc0306B's HA helix: 181 999 angles and heights for
    182 000 frames, the last missing): the frame without an angle is no projection, and the others are what they were."""
    whole = bliss.open_scan(str(_write_scan(tmp_path / "whole", "sample_HA", heights_mm=np.arange(10) * 0.5)))
    s = bliss.open_scan(str(_write_scan(tmp_path / "short", "sample_HA", angles_recorded=9, heights_mm=np.arange(9) * 0.5)))
    assert whole.n_proj == 10 and s.n_proj == 9 and s.entries["4.1"]["n_frames"] == 9 and whole.entries["4.1"]["n_frames"] == 10
    np.testing.assert_array_equal(s.angles_deg, ANGLES[:9])
    np.testing.assert_array_equal(s.unwrapped_angles_deg, whole.unwrapped_angles_deg[:9])
    np.testing.assert_array_equal(s.z_translation_m, whole.z_translation_m[:9])
    np.testing.assert_array_equal(s.projections.file_index, whole.projections.file_index[:9])
    np.testing.assert_array_equal(s.projections.frame_index, whole.projections.frame_index[:9])
    # the frames kept were recorded when they were: the ring current of each is unchanged, and so are darks and flats
    assert np.array_equal(s.control_A, whole.control_A[:9]) and np.array_equal(s.darks_control_A, whole.darks_control_A)
    assert all(np.array_equal(a, b) for a, b in zip(s.flats_control_A, whole.flats_control_A))
    assert [len(f) for f in s.flats] == [4, 4] and len(s.darks) == 3
    # the two are still one family (their projections differ by one)
    other = bliss.open_scan(str(_write_scan(tmp_path / "short", "sample_TA", yrot_mm=3.0, heights_mm=np.arange(10) * 0.5)))
    assert [x.name for x in bliss.pair_companions([s, other])["companions"]] == ["sample_TA_0001"]
    # the angles short and the heights whole: the frame is left out all the same
    s = bliss.open_scan(str(_write_scan(tmp_path / "angles", "sample_HA", angles_recorded=9, heights_mm=np.arange(10) * 0.5)))
    assert s.n_proj == 9 and len(s.z_translation_m) == 9
    # any other count is an error, where the motor's one position once stood for every frame
    with pytest.raises(ValueError, match="8 values of mrsrot are recorded for 10 frames"):
        bliss.open_scan(str(_write_scan(tmp_path / "two", "sample_HA", angles_recorded=8)))
    # a detector stopping a few frames short of the trigger train trims the trailing unmatched motor entries
    s_extra = bliss.open_scan(str(_write_scan(tmp_path / "extra", "sample_HA", angles_recorded=13, heights_mm=np.arange(13) * 0.5)))
    assert s_extra.n_proj == 10 and len(s_extra.z_translation_m) == 10
    np.testing.assert_array_equal(s_extra.angles_deg, whole.angles_deg)
    np.testing.assert_array_equal(s_extra.z_translation_m, whole.z_translation_m)


def test_an_entry_stopped_early_keeps_the_frames_it_wrote(tmp_path):
    """An entry stopped before its end records the positions of every exposure planned but writes fewer frames
    (PHerc1482 D_TA, ESRF 2026-12-01: 102 000 angles and heights for 101 998 frames; its timer arrays empty): the
    frames are the first ones, at the first positions."""
    whole = bliss.open_scan(str(_write_scan(tmp_path / "whole", "sample_HA", heights_mm=np.arange(10) * 0.5)))
    master = _write_scan(tmp_path / "stopped", "sample_HA", heights_mm=np.arange(10) * 0.5)
    with h5py.File(master, "r+") as f:
        e = f["4.1/measurement"]
        for name, values in (("mrsrot", np.concatenate([ANGLES, ANGLES[-1] + [0.9, 1.8]])), ("mrsz", np.arange(12) * 0.5),
                             ("mrsrot_delta", np.zeros(0)), ("mrsrot_period", np.zeros(0))):
            units = e[name].attrs.get("units")
            del e[name]
            e[name] = values
            if units is not None:
                e[name].attrs["units"] = units
    s = bliss.open_scan(str(master))
    assert s.n_proj == 10 and s.entries["4.1"]["n_frames"] == 10
    np.testing.assert_array_equal(s.angles_deg, whole.angles_deg)
    np.testing.assert_array_equal(s.z_translation_m, whole.z_translation_m)
    np.testing.assert_array_equal(s.projections.frame_index, whole.projections.frame_index)


def test_a_companion_stopped_a_few_frames_early_is_one(tmp_path):
    """A TA stopped two frames before its end (PHerc1482 D_TA, ESRF 2026-12-01: 101 998 frames of 102 000) is still
    the HA's companion, at the HA's step; one of as few frames over the same range (another step) is not, nor one
    that stopped degrees and more than a hundredth of its frames early. (Stopped early by a hundredth of its frames
    or less, whatever the degrees: tests/test_reconstruct_tool.py.)"""
    step = 0.05
    ha = bliss.open_scan(str(_write_scan(tmp_path / "a", "sample_HA", angles=300 + step * np.arange(10))))
    short = bliss.open_scan(str(_write_scan(tmp_path / "a", "sample_TA", yrot_mm=10.9, angles=300 + step * np.arange(8))))
    pair = bliss.pair_companions([ha, short])
    assert pair["main"].name == "sample_HA_0001" and pair["companion"].name == "sample_TA_0001"
    coarse = bliss.open_scan(str(_write_scan(tmp_path / "b", "sample_TA", yrot_mm=10.9, angles=np.linspace(300, 300 + 9 * step, 8))))
    with pytest.raises(ValueError, match="not compatible companions"):
        bliss.pair_companions([ha, coarse])
    wide = bliss.open_scan(str(_write_scan(tmp_path / "c", "sample_HA", angles=300 + 10.0 * np.arange(10))))
    stopped = bliss.open_scan(str(_write_scan(tmp_path / "c", "sample_TA", yrot_mm=10.9, angles=300 + 10.0 * np.arange(8))))
    with pytest.raises(ValueError, match="not compatible companions"):                 # 20 deg and 2 of 10 frames short
        bliss.pair_companions([wide, stopped])


def _unfinish(master, whole_files, angles):
    """Turn the scan of _write_scan into one whose projections are still being recorded, as BLISS leaves its master
    until the entry ends: no end time on the sequence and on 4.1, no frame dataset (measurement/det3 links to an
    image that is not there yet), latched lists of the angles so far, nothing after the entry, and in scan0004 the
    detector's files of 2 frames each, `whole_files` whole ones and one more that is being written."""
    with h5py.File(master, "a") as f:
        del f["5.1"], f["1.1/end_time"], f["4.1/end_time"], f["4.2/end_time"], f["4.1/instrument/det3/image"]
        e = f["4.1"]
        e.require_group("instrument/det3")["description"] = "camera"
        e["measurement/det3"] = h5py.SoftLink("/4.1/instrument/det3/image")
        for name in ("mrsrot", "mrsz", "mrsrot_delta", "mrsrot_period"):
            del e["measurement/" + name]
        e["measurement/mrsrot"] = ANGLES[:angles]
        e["measurement/mrsz"] = np.arange(angles + 2) * 0.5          # (flushed a little later than the angles)
        e["measurement/mrsz"].attrs["units"] = "mm"
        e["measurement/mrsrot_raw"] = np.zeros(2 * (angles + 1) + 1, np.int32)
        e["measurement/epoch_trig"] = 1746864009.5 + 2.0 * np.arange(angles + 1)
    sub = master.parent / "scan0004"
    for old in sub.iterdir():
        old.unlink()
    for i in range(whole_files + 1):
        with h5py.File(sub / f"det3_{i:04d}.h5", "w") as lf:
            lf.create_dataset("/entry_0000/instrument/det3/data", data=np.full((2 if i < whole_files else 1, ROWS, COLS), 100 + i, np.uint16))


def test_projections_still_being_recorded(tmp_path):
    """A scan in progress: until its projections' entry ends the master holds the angles and heights so far and no
    frame dataset. The projections are then the frames of the detector's whole files (the last file there may be
    the one being written) that the record already describes."""
    whole = bliss.open_scan(str(_write_scan(tmp_path / "whole", "sample_HA", heights_mm=np.arange(10) * 0.5)))
    assert not whole.being_recorded
    # 7 angles recorded, 4 whole files of 2 frames and a fifth being written: 7 frames (the record is the shorter)
    master = _write_scan(tmp_path / "live", "sample_HA", heights_mm=np.arange(10) * 0.5)
    _unfinish(master, whole_files=4, angles=7)
    s = bliss.open_scan(str(master))
    assert s.being_recorded and s.end_time == "" and s.n_proj == 7 and s.entries["4.1"]["n_frames"] == 7
    np.testing.assert_array_equal(s.angles_deg, ANGLES[:7])
    np.testing.assert_array_equal(s.z_translation_m, whole.z_translation_m[:7])
    assert [os.path.basename(f) for f in s.projections.files] == [f"det3_{i:04d}.h5" for i in range(4)]
    np.testing.assert_array_equal(s.projections.file_index, [0, 0, 1, 1, 2, 2, 3])
    np.testing.assert_array_equal(s.projections.frame_index, [0, 1, 0, 1, 0, 1, 0])
    assert s.projections.dataset == "/entry_0000/instrument/det3/data"
    s.check_files()
    # what is finished is what it was: the darks, the first flats (the second series is not there yet)
    assert len(s.darks) == 3 and [len(f) for f in s.flats] == [4]
    assert np.array_equal(s.darks_control_A, whole.darks_control_A) and np.array_equal(s.flats_control_A[0], whole.flats_control_A[0])
    # the ring current of each frame so far, from the monitors recorded so far, over the time the entry has run
    assert np.isfinite(s.control_A).all() and 0.0812 < s.control_A.min() and s.control_A.max() < 0.0902
    # 9 angles recorded and 3 whole files: 6 frames (the files are the shorter), and the fourth file is not read
    master = _write_scan(tmp_path / "files", "sample_HA", heights_mm=np.arange(10) * 0.5)
    _unfinish(master, whole_files=3, angles=9)
    s = bliss.open_scan(str(master))
    assert s.n_proj == 6 and len(s.projections.files) == 3 and len(s.z_translation_m) == 6
    # nothing whole yet: no projections, as before
    master = _write_scan(tmp_path / "none", "sample_HA", heights_mm=np.arange(10) * 0.5)
    _unfinish(master, whole_files=0, angles=1)
    with pytest.raises(ValueError, match="no projection frames"):
        bliss.open_scan(str(master))


def test_missing_detector_file(tmp_path):
    master = _write_scan(tmp_path, "sample_HA")
    (master.parent / "scan0004" / "det3_0001.h5").unlink()
    s = bliss.open_scan(str(master))           # a partial copy opens ...
    with pytest.raises(ValueError, match="1 detector files missing"):
        s.check_files()                        # ... and says what is missing
    assert bliss.discover_scans(str(tmp_path), require_files=True) == []


def test_discover_and_pair(tmp_path):
    _write_scan(tmp_path, "sample_TA", yrot_mm=10.9)
    _write_scan(tmp_path, "sample_HA")
    (tmp_path / "not_a_scan").mkdir()
    scans = bliss.discover_scans(str(tmp_path))
    assert [s.name for s in scans] == ["sample_HA_0001", "sample_TA_0001"]
    pair = bliss.pair_companions(scans)
    assert pair["main"].name == "sample_HA_0001" and pair["companion"].name == "sample_TA_0001"
    assert [s.name for s in pair["companions"]] == ["sample_TA_0001"]
    alone = bliss.pair_companions(scans[:1])                     # a scan alone: itself, without companions
    assert alone["main"].name == "sample_HA_0001" and alone["companion"] is None and alone["companions"] == []
    with pytest.raises(ValueError, match="expected one HA/TA family, found 0"):
        bliss.pair_companions([])


def test_discover_masters_copied_without_their_scan_folders_and_a_column_under_another_name(tmp_path):
    """The projection downloader's metadata: <dataset>/<dataset>_0001.h5; and a family whose last column was recorded
    under another sample name (PHercParis4 at 2.4 um: .._B_HA, .._B_TA, .._B_TA2, .._C_TA3)."""
    import shutil
    for name, yrot in (("p_B_HA", 4.8), ("p_B_TA", 14.5), ("p_B_TA2", 24.2), ("p_C_TA3", 33.9)):
        master = _write_scan(tmp_path / "raw", name, yrot_mm=yrot)
        (tmp_path / "metadata" / name).mkdir(parents=True)
        shutil.copy(master, tmp_path / "metadata" / name / f"{name}_0001.h5")
    scans = bliss.discover_scans(str(tmp_path / "metadata"))
    assert sorted(s.name for s in scans) == ["p_B_HA_0001", "p_B_TA2_0001", "p_B_TA_0001", "p_C_TA3_0001"]
    family = bliss.pair_companions(scans)
    assert family["main"].name == "p_B_HA_0001" and [s.name for s in family["companions"]] == ["p_B_TA_0001", "p_B_TA2_0001", "p_C_TA3_0001"]
    # a column of another base name at a place the family already holds does not join it
    master = _write_scan(tmp_path / "raw", "p_D_TA3", yrot_mm=33.9)
    (tmp_path / "metadata" / "p_D_TA3").mkdir()
    shutil.copy(master, tmp_path / "metadata" / "p_D_TA3" / "p_D_TA3_0001.h5")
    family = bliss.pair_companions(bliss.discover_scans(str(tmp_path / "metadata")))
    assert [s.name for s in family["companions"]] == ["p_B_TA_0001", "p_B_TA2_0001"]


def test_parse_tetra_name():
    assert bliss.parse_tetra_name("SCROLLS_PHerc0343P_HA_0001") == dict(base="SCROLLS_PHerc0343P", kind="HA", rank=0, suffix="_0001", crash=False)
    assert bliss.parse_tetra_name("x_TA2_fc__0003_0002") == dict(base="x", kind="TA2", rank=2, suffix="_0003_0002", crash=True)
    assert bliss.parse_tetra_name("plain_0001") is None
