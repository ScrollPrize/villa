"""SheetKeeper v0.2 June-mesh demo — see DEMO.md (protocol stated pre-run).

Runs the real pipeline on a window of the real June PHercParis4 mesh:
SheetKeeper ensemble pass + the two baseline arms under Knights'
PROTOCOL, plus a leave-out evaluation whose carved-out traced vertices
are the only held-out labels used anywhere.

Usage: python3 demo/run_demo.py [--june-dir PATH] [--out DIR] </dev/null
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

PKG = Path(__file__).resolve().parent.parent
ROWS, COLS = (1560, 1660), (5800, 8150)
GT_LOCAL = (50, 1186)            # global quad (1610, 6987) in window coords
GT_SPAN_ROWS, GT_SPAN_COLS = (50, 52), (1186, 1194)
VOXEL_UM = 2.4
CM2_PER_VOX2 = (VOXEL_UM * 1e-4) ** 2
RUN_ID = "june-window-demo-2026-12-29"


def stage_package() -> Path:
    td = tempfile.mkdtemp(prefix="sheetkeeper-demo-")
    (Path(td) / "sheetkeeper").symlink_to(PKG)
    sys.path.insert(0, td)
    return Path(td)


def load_june(june_dir: Path):
    planes = []
    for n in ("x.tif", "y.tif", "z.tif"):
        with Image.open(june_dir / n) as im:
            planes.append(np.asarray(im, dtype=np.float32))
    return np.stack(planes, axis=-1)


def write_window(xyz, valid_meta, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, n in enumerate(("x.tif", "y.tif", "z.tif")):
        Image.fromarray(xyz[..., k].astype(np.float32)).save(out_dir / n)
    (out_dir / "meta.json").write_text(json.dumps(valid_meta, indent=2))


def quad_area_cm2(xyz, quad_mask):
    a = xyz[:-1, :-1][quad_mask]; b = xyz[:-1, 1:][quad_mask]
    c = xyz[1:, 1:][quad_mask]; d = xyz[1:, :-1][quad_mask]
    if len(a) == 0:
        return 0.0
    area = 0.5 * (np.linalg.norm(np.cross(b - a, c - a), axis=-1)
                  + np.linalg.norm(np.cross(c - a, d - a), axis=-1))
    return float(area.sum()) * CM2_PER_VOX2


def n_components(mask, structure=None):
    _, n = nd.label(mask, structure=structure)
    return int(n)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--june-dir", default=str(
        Path.home() / "workspace/vesuvius-builds/foldfix-gate/june-mesh"
        / "20260623143441-on-20260411134726-2.4um.tifxyz"))
    ap.add_argument("--out", default=str(PKG / "demo" / "output"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stage_package()

    from sheetkeeper.core.orchestrator import SheetKeeper
    from sheetkeeper.core.topology import TopologyPrior
    from sheetkeeper.core import measurement as M
    from sheetkeeper.vendor import mesh_geometry
    from sheetkeeper.wrappers.retrace import RetraceWrapper
    from sheetkeeper.wrappers.scrollphase import ScrollphaseWrapper
    from sheetkeeper.wrappers.repair import RepairWrapper

    numbers: dict = {"run_id": RUN_ID}

    # ---------- build the window ----------
    full = load_june(Path(args.june_dir))
    crop = full[ROWS[0]:ROWS[1], COLS[0]:COLS[1]].copy()
    del full
    valid_i = np.isfinite(crop).all(-1) & (crop != -1.0).all(-1)
    meta = {"format": "tifxyz", "type": "seg", "scale": [0.05, 0.05],
            "voxel_size_um": VOXEL_UM, "uuid": "june-window-demo",
            "source_window_rows": list(ROWS), "source_window_cols": list(COLS)}
    win_dir = out / "june_window_2.4um"
    write_window(crop, meta, win_dir)
    win_hash = hashlib.sha256((win_dir / "x.tif").read_bytes()).hexdigest()

    # seed: global (1610, 6985) -> local (50, 185); nearest valid if needed
    sr, sc = 50, 185
    if not valid_i[sr, sc]:
        dist = np.where(valid_i, 0.0, 1.0)
        idx = nd.distance_transform_edt(~valid_i, return_indices=True)
        sr, sc = (int(idx[0][50, 185]), int(idx[1][50, 185]))
    seed = tuple(float(v) for v in crop[sr, sc])
    numbers["seed_grid_vertex_local"] = [sr, sc]
    numbers["window_valid_vertices"] = int(valid_i.sum())
    numbers["window_vertices"] = int(valid_i.size)

    # ---------- helpers ----------
    def sequential_chain(window_dir):
        prior = TopologyPrior().fit_or_load(window_dir, seed)
        grown = RetraceWrapper().grow(window_dir, seed, seed, prior)
        rec = ScrollphaseWrapper().reconnect(window_dir, grown, 0.6, prior)
        rep = RepairWrapper().fill(window_dir, rec)
        return grown, rec, rep

    def baseline_b_counts(grown, rec, rep, raw_valid):
        q_mask = raw_valid & ~grown["valid"]
        return {
            "grow_sites_inspected": n_components(q_mask),
            "joins_inspected": int(rec["joins_proposed"]),
            "repair_regions_inspected": len(rep["regions_filled"]) + len(rep["regions_abstained"]),
        }

    def baseline_a_count(xyz, valid):
        invalid_comp = n_components(~valid)
        flags = np.zeros((valid.shape[0] - 1, valid.shape[1] - 1), bool)
        for r0, sig in mesh_geometry.iter_block_signals(xyz, valid, block_rows=256):
            fl = mesh_geometry.flag_quads(sig, 0.0, 120.0)
            flags[r0:r0 + fl.shape[0]] = fl
        return {"invalid_components": invalid_comp,
                "fold_flag_components": n_components(flags),
                "fold_flag_quads": int(flags.sum())}

    def refused_join_ids(proposal):
        # refused joins AND repair abstentions are both presented to
        # the operator (see DEMO.md's correction note)
        ids = []
        for s in proposal["still_human_sites"]:
            if s["kind"] == "rejected_join":
                key = f"join:{s['bbox_rows']}:{s['bbox_cols']}"
                ids.append(hashlib.sha256(key.encode()).hexdigest()[:16])
            elif s["kind"] == "repair_abstained":
                key = f"abstain:{s['bbox_rows']}:{s['bbox_cols']}"
                ids.append(hashlib.sha256(key.encode()).hexdigest()[:16])
        return ids

    def sk_interventions(proposal):
        ids = [r["region_id"] for r in proposal["disagreements"]] + refused_join_ids(proposal)
        return len(ids), ids

    # ---------- MAIN PASS ----------
    sk = SheetKeeper(win_dir)
    proposal = sk.run(seed, seed, out / "main_proposal")
    masks = sk.last_partition_masks
    sk_main_n, sk_main_ids = sk_interventions(proposal)
    still_main = len(proposal["still_human_sites"])
    refused_main = sum(1 for s in proposal["still_human_sites"] if s["kind"] == "rejected_join")
    abstained_main = still_main - refused_main
    numbers["main"] = {
        "pre_accepted_area_cm2": proposal["pre_accepted_area_cm2"],
        "partition_disagreement_regions": proposal["intervention_count"],
        "refused_joins": refused_main,
        "repair_abstained": abstained_main,
        "sheetkeeper_interventions": sk_main_n,
        "sheet_index": proposal["sheet_index_summary"],
    }
    # GT-span qualitative check (reviewer labels; never in a rate):
    # report the join covering the span in every hypothesis, with the
    # gate that decided it (seam score vs topology prior).
    gt_pre = bool(masks["pre"][GT_SPAN_ROWS[0]:GT_SPAN_ROWS[1],
                               GT_SPAN_COLS[0]:GT_SPAN_COLS[1]].any())
    gt_joins = []
    for hi, h in enumerate(sk.last_hypotheses):
        thresh = (0.6, 0.75)[hi % 2]  # run() iterates (prior x 0.6/0.75) in order
        for j in h["reconnected"].get("joins", []):
            if (j["bbox_rows"][0] <= GT_SPAN_ROWS[1] - 1 and j["bbox_rows"][1] >= GT_SPAN_ROWS[0]
                    and j["bbox_cols"][0] <= GT_SPAN_COLS[1] - 1 and j["bbox_cols"][1] >= GT_SPAN_COLS[0]):
                gt_joins.append({"prior": h["use_prior"], "threshold": thresh,
                                 "score": j["score"], "topology_verdict": j["topology_verdict"],
                                 "accepted": j["accepted"]})
    numbers["gt_span_check"] = {
        "gt_span_pre_accepted_any": gt_pre,
        "gt_join_records": gt_joins,
        "gt_join_accepted_in_any_hypothesis": any(j["accepted"] for j in gt_joins),
    }

    grown_b, rec_b, rep_b = sequential_chain(win_dir)
    b_main = baseline_b_counts(grown_b, rec_b, rep_b, valid_i)
    b_main_n = sum(b_main.values())
    b_main_still = len(rep_b["regions_abstained"]) + int(rec_b["stripe_repair_stats"]["gaps_rejected_chord_ratio"]) \
        + int(rec_b["stripe_repair_stats"]["gaps_rejected_tangent_angle"]) \
        + int(rec_b["stripe_repair_stats"]["gaps_rejected_arc_or_step"])
    numbers["baseline_b_main"] = {**b_main, "interventions": b_main_n,
                                  "stripe_repair_stats": rec_b["stripe_repair_stats"],
                                  "joins_accepted": rec_b["joins_accepted"]}
    a_main = baseline_a_count(crop, valid_i)
    a_main_n = a_main["invalid_components"] + a_main["fold_flag_components"]
    numbers["baseline_a_main"] = {**a_main, "interventions": a_main_n}

    # ---------- LEAVE-OUT ----------
    truth = crop.copy()
    carved = np.zeros(valid_i.shape, bool)
    sites = []
    H, W = valid_i.shape
    # candidates: every fully-traced 14x24 block (stride 3); pick 6
    # evenly spaced by row-major index so sites spread over the window
    cands = []
    for r in range(4, H - 18, 3):
        for c in range(4, W - 28, 3):
            if valid_i[r:r + 14, c:c + 24].all():
                cands.append((r, c))
    assert len(cands) >= 6, f"only {len(cands)} leave-out candidates"
    for k in range(6):
        r, c = cands[int(k * (len(cands) - 1) / 5)]
        assert not carved[max(0, r - 2):r + 16, c:c + 26].any(), "sites overlap"
        carved[r:r + 2, c:c + 8] = True
        sites.append([r, c])
    holed = crop.copy()
    holed[carved] = -1.0
    eval_dir = out / "june_window_leaveout_2.4um"
    write_window(holed, {**meta, "uuid": "june-window-leaveout"}, eval_dir)
    numbers["leaveout_sites_local"] = sites
    numbers["leaveout_vertices"] = int(carved.sum())

    sk_e = SheetKeeper(eval_dir)
    proposal_e = sk_e.run(seed, seed, out / "eval_proposal")
    masks_e = sk_e.last_partition_masks
    sk_eval_n, sk_eval_ids = sk_interventions(proposal_e)
    still_eval = len(proposal_e["still_human_sites"])
    rep_e = masks_e["representative"]
    dist_e = np.linalg.norm(rep_e - truth, axis=-1)
    pre_e = masks_e["pre"]
    correct_v = carved & pre_e & (dist_e <= 1.0)
    incorrect_v = carved & pre_e & (dist_e > 1.0)
    unverified_v = carved & ~correct_v & ~incorrect_v
    # verified area: carved-hole quads with all 4 corners verified-correct
    cq = (correct_v[:-1, :-1] & correct_v[:-1, 1:] & correct_v[1:, :-1] & correct_v[1:, 1:])
    # restrict to quads inside carved rects (all corners carved)
    carved_q = (carved[:-1, :-1] & carved[:-1, 1:] & carved[1:, :-1] & carved[1:, 1:])
    sk_verified_area = quad_area_cm2(truth, cq & carved_q)
    numbers["leaveout_sheetkeeper"] = {
        "interventions": sk_eval_n,
        "partition_regions": proposal_e["intervention_count"],
        "still_human_sites": still_eval,
        "elements_correct": int(correct_v.sum()),
        "elements_incorrect": int(incorrect_v.sum()),
        "elements_unverified": int(unverified_v.sum()),
        "verified_area_cm2": sk_verified_area,
        "pre_accepted_area_cm2": proposal_e["pre_accepted_area_cm2"],
    }

    grown_be, rec_be, rep_be = sequential_chain(eval_dir)
    b_eval = baseline_b_counts(grown_be, rec_be, rep_be, valid_i & ~carved)
    b_eval_n = sum(b_eval.values())
    final_be = rep_be["points"]
    valid_be = rep_be["valid"]
    dist_be = np.linalg.norm(final_be.astype(np.float64) - truth, axis=-1)
    correct_b = carved & valid_be & (dist_be <= 1.0)
    incorrect_b = carved & valid_be & (dist_be > 1.0)
    unverified_b = carved & ~correct_b & ~incorrect_b
    cq_b = (correct_b[:-1, :-1] & correct_b[:-1, 1:] & correct_b[1:, :-1] & correct_b[1:, 1:])
    b_verified_area = quad_area_cm2(truth, cq_b & carved_q)
    b_eval_still = len(rep_be["regions_abstained"])
    numbers["leaveout_baseline_b"] = {
        **b_eval, "interventions": b_eval_n,
        "elements_correct": int(correct_b.sum()),
        "elements_incorrect": int(incorrect_b.sum()),
        "elements_unverified": int(unverified_b.sum()),
        "verified_area_cm2": b_verified_area,
    }
    a_eval = baseline_a_count(holed, valid_i & ~carved)
    a_eval_n = a_eval["invalid_components"] + a_eval["fold_flag_components"]
    numbers["leaveout_baseline_a"] = {**a_eval, "interventions": a_eval_n}

    # ---------- records + harness audit ----------
    from sheetkeeper.harness.sheetkeeper_harness import harness as KH
    cfg_hash = hashlib.sha256(json.dumps(
        KH.ProtocolConfig().__dict__, sort_keys=True).encode()).hexdigest()
    common = {"agreement_threshold": 0.90, "protocol_version": KH.PROTOCOL_VERSION,
              "config_hash": cfg_hash, "run_id": RUN_ID,
              "code_version": "sheetkeeper-v0.2-demo",
              "area_scale_source": "voxel 2.4 um (segment directory name); cm2 = vox^2 x (2.4e-4)^2; 3D quad areas",
              "input_hashes": {"june_window_x_tif_sha256": win_hash}}
    NV = int(valid_i.size)
    full_records = []
    cube_records = []

    def add(cube, arm, interventions, ids, verified, label_source,
            n_corr, n_inc, n_unv, still_human):
        full = {"cube_id": cube, "arm": arm, "interventions": interventions,
                "intervention_region_ids": ids,
                "verified_correct_area_cm2": verified,
                "label_source": label_source,
                "n_elements_verified_correct": n_corr,
                "n_elements_incorrect": n_inc,
                "n_elements_unverified": n_unv,
                "frozen_count": 0, "reconnected_count": 0,
                "still_human_count": still_human,
                "total_regions": still_human, **common}
        errs = M.validate_audit_record(full)
        if errs:
            raise SystemExit(f"audit record invalid ({cube}/{arm}): {errs}")
        full_records.append(full)
        cube_records.append(M.cube_record(
            cube, arm, interventions, verified,
            still_human_count=still_human, partition_declared=False))

    add("june-window-main", M.ARM_SHEETKEEPER, sk_main_n, sk_main_ids, 0.0,
        "none - no held-out labels applied to the as-traced window",
        0, 0, NV, still_main)
    add("june-window-main", M.ARM_BASELINE_B, b_main_n,
        [f"b-main-{i}" for i in range(b_main_n)], 0.0,
        "none - no held-out labels applied to the as-traced window",
        0, 0, NV, b_main_still)
    add("june-window-main", M.ARM_BASELINE_A, a_main_n,
        [f"a-main-{i}" for i in range(a_main_n)], 0.0,
        "none - manual-proxy produces no surface", 0, 0, NV, a_main_n)
    LO = "June input mesh's own traced vertices at 6 carved 2x8 sites, held out before the run"
    add("june-window-leaveout", M.ARM_SHEETKEEPER, sk_eval_n, sk_eval_ids,
        sk_verified_area, LO,
        int(correct_v.sum()), int(incorrect_v.sum()), int(unverified_v.sum()),
        still_eval)
    add("june-window-leaveout", M.ARM_BASELINE_B, b_eval_n,
        [f"b-eval-{i}" for i in range(b_eval_n)], b_verified_area, LO,
        int(correct_b.sum()), int(incorrect_b.sum()), int(unverified_b.sum()),
        b_eval_still)
    add("june-window-leaveout", M.ARM_BASELINE_A, a_eval_n,
        [f"a-eval-{i}" for i in range(a_eval_n)], 0.0,
        "none - manual-proxy produces no surface",
        0, 0, int(carved.sum()), a_eval_n)

    audit = M.build_audit(
        cube_records, run_id=RUN_ID,
        data_provenance=("PARTIAL/DEMO run (PROTOCOL §1): one window (rows 1560-1660 x "
                         "cols 5800-8150) of the public June PHercParis4 tifxyz mesh; "
                         "leave-out labels = the window's own carved-out traced vertices; "
                         "Baseline A is a labelled manual-proxy; no human operator ran — "
                         "presentations counted mechanically, presented regions left unresolved"))
    (out / "audit.json").write_text(M.audit_to_json(audit))
    (out / "audit.txt").write_text(M.render_text(audit))
    (out / "records.json").write_text(json.dumps(
        {"records": cube_records, "full_audit_records": full_records}, indent=2))
    (out / "demo_numbers.json").write_text(json.dumps(numbers, indent=2))

    print(json.dumps(numbers, indent=2))
    print("\n=== harness audit ===")
    print(M.render_text(audit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
