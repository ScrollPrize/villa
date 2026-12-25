"""Recreate the registered external_08-x figure from the public archive."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from io import BytesIO
from pathlib import Path
import numpy as np
from scipy import ndimage
from PIL import Image, ImageDraw, ImageFont
from truth import load, start, contacts, here, digest, encode, check, read, sha, save

extent = "94ab1b370a4681d0817548321268751d69fa1d8be9f07a4f0076b7937083d98d"
colors = [
    "#46dbc5",
    "#ffae58",
    "#af9bff",
    "#f7779e",
    "#9fdb62",
    "#8ec9ff",
    "#ffb9ec",
    "#d2dfa7",
    "#ee764b",
]
case = "external_08-x"


def orient(volume, y):
    return volume.swapaxes(1, 2) if y else volume


def context(a):
    obj, index, refs, pins, summaries, _ = start(a)
    extra = read(here / "extent.json", extent)
    for k in ("blocks", "cubes"):
        check(not set(obj.register[k]) & set(extra[k]), "redundant source")
        obj.register[k].update(extra[k])
    check(
        all(
            obj.register["cubes"][k]["origin"] == p["origin"]
            for k, p in obj.tiles.items()
        ),
        "extent",
    )
    _, _, _, witnesses, _, _ = contacts.read_index(a.release)
    return obj, index, refs, pins, summaries, witnesses


def whole(row, pred):
    m = np.zeros(int(pred.max()) + 1, dtype="<u2")
    for k, v in row["labels"].items():
        check(0 < int(k) < len(m) and 0 < v < 256, "ID")
        m[int(k)] = v
    check((m[pred] != 0).sum() == (pred != 0).sum(), "unmapped")
    return m[pred].astype("u1")


def data(ctx, key, pool):
    obj, index, refs, pins, summaries, table = ctx
    check(key in index["study"], "unknown case")
    r = index["study"][key]["record"]["run"]
    a, b = r["assignments"]
    order = [a["name"], key[:-2], b["name"]]
    y = key.endswith("-y")
    o = np.array(a["origin"])
    step = np.array([0, 256, 0] if y else [256, 0, 0])
    for j, k in enumerate(order):
        check(np.array_equal(pins[k]["origin"], o + j * step), "order")
    [(tag, _, middle, faces)] = list(contacts.volumes(index, only=key))
    check(tag == key, "case")
    pre = obj.side(order[0])
    post = obj.side(order[2])
    check(
        np.array_equal(faces[0], orient(pre, y)[:, :, -1])
        and np.array_equal(faces[1], orient(post, y)[:, :, 0]),
        "face orientation",
    )
    pred = np.concatenate(
        [orient(part, y) for part in (whole(a, pre), middle, whole(b, post))], axis=2
    )
    del pre, post, faces, middle
    ct = np.concatenate([orient(obj.center(k, pool), y) for k in order], axis=2)
    raw = []
    for k in order:
        label = load(pins[k], "mask", summaries[k]["truth"])[0]
        if k == order[1]:
            check(digest(label) == refs[key]["source"], "held-out reference")
        raw.append(orient(label, y))
    mask = np.concatenate(raw, axis=2)
    del raw, label
    values = np.unique(mask)
    check(values[0] == 0 and len(values) <= 256, "label encoding")
    lut = np.zeros(int(values[-1]) + 1, "u1")
    lut[values] = np.arange(len(values), dtype="u1")
    truth = lut[mask]
    check(np.array_equal(values[truth], mask), "reference palette")
    cards = []
    per_z = []
    for entry, color in zip(r["witnesses"], colors):
        u = entry["id"]
        t = table[key, u]
        ref = int(t["reference"])
        check(len(entry["contacts"]) == 2 and ref in values, "path evidence")
        modes = [int(t[s + "_mode"]) for s in ("left", "center", "right")]
        within = pred == u
        c = within[:, :, 256:512]
        count = int(c.sum())
        hit = int(((mask[:, :, 256:512] == ref) & c).sum()) if ref else 0
        check(
            count == int(t["voxels"]) == entry["volume"] and hit == int(t["correct"]),
            "score",
        )
        per_z.append(within.reshape(256, 256, 3, 256).sum(axis=(1, 3)))
        cards.append(
            dict(
                **entry,
                ref=ref,
                code=int(lut[ref]),
                hit=hit,
                color=color,
                modes=modes,
                preferred=int(per_z[-1].min(axis=1).argmax()),
            )
        )
    check(len(cards) == len(r["witnesses"]), "all paths")
    opening = int(sum(per_z).min(1).argmax()) if cards else 128
    arrays = dict(ct=ct, pred=pred, truth=truth)
    check(
        all(
            a.shape == (256, 256, 768) and a.dtype == np.uint8 for a in arrays.values()
        ),
        "geometry",
    )
    cfg = dict(
        shape=list(ct.shape),
        volume=r["study"]["volume_id"],
        base=o.tolist(),
        pitch=r["study"]["voxel_um"],
        witnesses=cards,
        values=values.tolist(),
        order=order,
        run=sha(encode(r)),
        study=sha(encode(refs[key])),
        z=opening,
        y=y,
        case=key,
        hashes={k: digest(t) for k, t in arrays.items()},
    )
    return arrays, cfg


def choose(path):
    """Find XY components reaching both interfaces. No reference input."""
    crossings = []
    for z, plane in enumerate(path):
        groups, n = ndimage.label(plane, np.ones((3, 3), dtype=bool))
        ends = []
        for x in [256, 512]:
            left, right = groups[:, x-1], groups[:, x]
            ends.append(np.bincount(left[left == right], minlength=n+1))
        for component in range(1, n+1):
            low, high = [int(c[component]) for c in ends]
            if min(low, high):
                crossings.append((z, low, high))
    # Earliest plane when the weaker of the two contacts is tied.
    return max(crossings, key=lambda c: min(c[1:])), crossings


def render(arrays, meta):
    for k, a in arrays.items():
        check(digest(a) == meta["hashes"][k], "display input " + k)
    path = arrays["pred"] == 7
    (z, low, high), spanning = choose(path)
    check((z, low, high) == (201, 15, 15) and len(spanning) == 4, "slice selection")
    w, = [v for v in meta["witnesses"] if v["id"] == 7]
    check(meta["values"][w["code"]] == w["ref"] == 351, "reference ID")
    contacts = [int(np.count_nonzero(path[:, :, x-1] & path[:, :, x])) for x in (256,512)]
    check(contacts == [c["count"] for c in w["contacts"]] == [2547,625], "contacts")
    ref = arrays["truth"] == w["code"]
    mid = np.s_[:, :, 256:512]
    hit, count, possible = [int(a[mid].sum()) for a in (ref & path, path, ref)]
    check((hit, count, possible) == (780588, 782273, 1067869), "3D score")
    print("crossings (z, low, high)", spanning, "3D contacts", contacts)
    print("3D matches", hit, "predicted", count, "reference", possible)
    q = path[z]
    t = ref[z]
    inside = np.zeros_like(q)
    inside[:, 256:512] = True
    print("2D matches, predicted, reference", *(int(np.count_nonzero(v & inside)) for v in (t & q, q, t)))

    # A fixed denoised window for display only. No CT or mask arrays are exported.
    a = ndimage.gaussian_filter(arrays["ct"][z].astype(float), 0.65)
    a = np.clip((a-12) / 215, 0.0, 1.0) ** 0.85
    gray = 15 + 202 * a[:, :, None]
    paper = "#f7f8f5"
    dark = "#102c3a"
    muted = "#385667"
    teal = "#006f6b"
    blue = (100, 183, 255)
    mint = (36, 238, 199)
    gold = (255, 196, 64)
    red = (253, 84, 63)
    rows = [
        ("ct", "01   CT section", "One display window for all rows",
         ["Scroll 1A   /   54 keV", "7.91 µm per voxel", "X increases right, Y down"], []),
        ("before", "02   Open gap", "Neighbor IDs before the join",
         ["Left     external_02   /   ID 10", "Right   blind_14   /   ID 2", "No center labels supplied"],
         [(q & ~inside, blue)]),
        ("path", "03   Proposed path", "Path 7 in turquoise",
         [f"Section contacts    {low} and {high}", "Volume contacts    2,547 and 625", "26-connected in 3D"],
         [(q, mint)]),
        ("reference", "04   Held-out labels", "Reference 351 in gold",
         ["Other labels in blue-gray", "Ends determine the ID", "Center reserved for scoring"],
         [((arrays["truth"][z] > 0) & ~t, (111, 148, 181)), (t, gold)]),
        ("score", "05   Center check", "Turquoise match   /   red error",
         ["Gold marks missed reference", f"{hit:,} of {count:,} match in 3D",
          f"Precision  {hit/count:.2%}   ·   recall  {hit/possible:.2%}"],
         [(q & ~inside, blue), (t & ~q & inside, gold), (q & inside & ~t, red), (q & inside & t, mint)]),
    ]
    output = {}
    width = 1160
    def text(d, x, y, s, size=16, bold=False, color=dark):
        font = ImageFont.truetype("DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size)
        check(d.textlength(s, font=font) + x <= width-14, "text width " + s)
        d.text((x,y),s,fill=color,font=font,anchor="lt")
    def frame(items):
        im = Image.new("RGB",(width, 123 + len(items)*274 + 69),paper)
        d = ImageDraw.Draw(im)
        text(d,24,19,"SCROLLPHASE     /     PHERC. PARIS 4     /     EXTERNAL_08-X",15,True,teal)
        text(d,24,48,"Path 7 across one missing block",29,True)
        text(d,811,21,f"XY   /   global Z {meta['base'][2]+z:,}",20,True)
        text(d,811,56,f"Local slice {z} of 0–255",16,False,muted)
        for i,s in enumerate(("Left neighbor","Omitted block","Right neighbor")):
            text(d,24+256*i,95,s,15,True,teal if i==1 else muted)
        for j,(_,title,note,detail,layers) in enumerate(items):
            y=123+j*274
            rgb = np.repeat(gray,3,axis=2)
            for mask,color in layers:
                rgb[mask] = .25 * rgb[mask] + .75 * np.array(color)
            im.paste(Image.fromarray(np.rint(rgb).astype("u1")),(24,y))
            for x in (280,536):
                for yy in range(y+4,y+256,10):
                    d.line((x,yy,x,yy+3),fill="#f1f4e6")
            text(d,811,y+12,title,22,True)
            text(d,811,y+55,note,16,True,teal)
            for i,line in enumerate(detail):
                text(d,811,y+97+30*i,line,16,False,muted)
            d.line((811,y+223,811+round(1000/meta["pitch"]),y+223),fill=dark,width=4)
            text(d,950,y+215,"1 mm",15,True)
        y=123+len(items)*274
        text(d,24,y+5,"EduceLab-Scrolls   ·   EduceLab / University of Kentucky   ·   Vesuvius Challenge   ·   Parsons et al. (2023)",14,True,muted)
        text(d,24,y+32,"X 3280–4047   ·   Y 4560–4815   ·   Dotted lines mark tile boundaries. Counts cover the full component unless labeled section.",14,False,muted)
        b = BytesIO()
        im.save(b,format="PNG",optimize=True)
        return b.getvalue()
    for row in rows:
        output[row[0]+".png"] = frame([row])
    output["comparison.png"] = frame(rows)
    opening = meta["z"]
    plane = path[opening]
    original = ndimage.gaussian_filter(arrays["ct"][opening].astype(float), 0.65)
    gray = (15 + 202 * np.clip((original-12) / 215, 0.0, 1.0) ** 0.85)[:, :, None]
    counts = [int(np.count_nonzero(plane[:, x-1] & plane[:, x])) for x in (256,512)]
    check(opening == 67 and counts == [10, 0], "opening plane")
    z = opening
    output["opening.png"] = frame([("opening", "Original opening slice", "Path 7 leaves this plane",
        ["Section contacts    10 and 0", "Right contact occurs on other Z", "See slice 201 for both ends."],
        [(plane, mint)])])
    return output


def main(args):
    check(args.fetch, "enable the public archive with --fetch")
    ctx = context(args)
    ctx[0].metadata()
    with ThreadPoolExecutor(2) as pool:
        arrays, meta = data(ctx, case, pool)
    check(meta == json.loads((here / "examples.json").read_bytes())[case], "3D hashes")
    figures = render(arrays, meta)
    args.folder.mkdir(exist_ok=True, parents=True)
    for name, blob in figures.items():
        save(args.folder / name, blob)
        print(name, sha(blob))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--release", type=Path, default=here.parents[1])
    main(p.parse_args())
