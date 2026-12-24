#!/usr/bin/env python3
"""Re-issue the v5 chunk allowlist from the recovered roster (Amendment V3-A).

The submitted allowlist file (pin 84e0e05a...82fac) is lost; its per-key
chunk-body sha256 values are underivable without the fetch the gate
authorizes. What survives, HEAD-verified 2026-12-12 and reproduced
bit-exact on 2026-12-13, is the 485-key roster (keys + sizes + etags):

  RECOVERED_ROSTER_485.json  sha256 349bbd5c7a62049cdf5bb41bff173ff1b4590a165432cde80234603579c8a066
  source_key_roster_sha256   5aeea7f5aaf7d1b9998e5e6de07d539292cc0347254786757879aec7f0cd09b4
                             (sha256 of the LF-terminated sorted key list)

This generator emits an allowlist in the exact schema the post-render
validator consumes, sourced from the roster for chunk objects and from the
2026-12-13 first-hand S3 measurements for the 4 volume metadata objects.
It is a RE-ISSUANCE, not the lost original: the derivation is receipted in
REISSUED_ALLOWLIST_DERIVATION.json next to the output, and the re-issued
file carries a provenance block saying so. Per-key verification at fetch
time is size + etag + body md5 (== etag for these single-part objects) +
computed body sha256, receipted per key.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # build/amended-gate-v3 -> project root
ROSTER_PATH = ROOT / "build/work/asset-recovery/RECOVERED_ROSTER_485.json"
ROSTER_FILE_SHA256 = "349bbd5c7a62049cdf5bb41bff173ff1b4590a165432cde80234603579c8a066"
ROSTER_PIN = "5aeea7f5aaf7d1b9998e5e6de07d539292cc0347254786757879aec7f0cd09b4"
OUT_PATH = HERE / "RENDERER_EXACT_CHUNK_ALLOWLIST_V5_REISSUED.json"
RECEIPT_PATH = HERE / "REISSUED_ALLOWLIST_DERIVATION.json"

# First-hand S3 measurements, 2026-12-13 (evidence package
# evidence-pr2993-2026-12-13/volume-metadata-hashes.json): GET-verified
# size / etag / sha256 for the 4 volume metadata objects.
METADATA = {
    ".zattrs": {"size": 3018, "etag": "c792decadf526e26820c786d48dcddf0",
                "sha256": "97e968dbbf11cc856dc57648aaaa9e6cade5e6575472dcfdeac7cfa50f546dd9"},
    ".zgroup": {"size": 24, "etag": "e20297935e73dd0154104d4ea53040ab",
                "sha256": "2383746e67b4bcc2762b3f100f06c3fa2d5f149ab5a8e5da5d33521464a01959"},
    "0/.zarray": {"size": 239, "etag": "894843046828a271ee17773f7846cfbe",
                  "sha256": "964a946e6a1a62b73ef92898b7f71d31719280ef0f94fc4967b1080a6d64dc6c"},
    "metadata.json": {"size": 8531, "etag": "80960ecdc6277e784cc014b2f939597f",
                      "sha256": "092c709fb37b7248c2bbbbf8d0e1986cb2f690a4918860c2e4f19489fd807fd0"},
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    if sha256_file(ROSTER_PATH) != ROSTER_FILE_SHA256:
        print("FAIL_LOUD: roster file hash mismatch", file=sys.stderr)
        return 2
    roster = json.loads(ROSTER_PATH.read_text())
    objects = roster["objects"]
    keys = sorted(o["key"] for o in objects)
    pin = hashlib.sha256("".join(f"{k}\n" for k in keys).encode()).hexdigest()
    if pin != ROSTER_PIN or len(keys) != 485:
        print(f"FAIL_LOUD: roster pin/count mismatch pin={pin} n={len(keys)}", file=sys.stderr)
        return 2
    total = sum(o["size"] for o in objects)
    if total != 1_017_118_720:
        print(f"FAIL_LOUD: roster total bytes {total}", file=sys.stderr)
        return 2
    allowlist = {
        "schema": "savage-pherc1203-renderer-exact-chunk-allowlist/v2",
        "status": "ADMISSIBLE_TARGET_BLIND_PREFETCH_ROSTER",
        "provenance": {
            "reissued": True,
            "reissue_reason": (
                "The submitted allowlist file (sha256 pin 84e0e05abb0febfe80cfaa20e674aaa29ca6821e822a0c5bb43337dc19982fac) "
                "is lost and its per-key chunk-body sha256 values are underivable without the fetch the gate authorizes. "
                "This file was regenerated on 2026-12-13 under Amendment V3-A from the HEAD-verified recovered roster "
                "(RECOVERED_ROSTER_485.json) plus first-hand S3 measurements of the 4 volume metadata objects. "
                "It is NOT the lost original and is never represented as such."
            ),
            "roster_file": "build/work/asset-recovery/RECOVERED_ROSTER_485.json",
            "roster_file_sha256": ROSTER_FILE_SHA256,
            "metadata_source": "evidence-pr2993-2026-12-13/volume-metadata-hashes.json (GET-verified 2026-12-13)",
            "amendment": "V3-A (see AMENDMENT.md)",
        },
        "official_chunk_allowlist": {
            "count": len(objects),
            "keys_sha256_lf_terminated": pin,
            "total_bytes": total,
            "objects": [
                {"key": o["key"], "size": o["size"], "etag": o["etag"]}
                for o in sorted(objects, key=lambda o: o["key"])
            ],
        },
        "official_volume_metadata": [
            {"object": name, "official": METADATA[name]}
            for name in (".zattrs", ".zgroup", "0/.zarray", "metadata.json")
        ],
    }
    data = (json.dumps(allowlist, indent=2, sort_keys=True) + "\n").encode()
    OUT_PATH.write_bytes(data)
    digest = hashlib.sha256(data).hexdigest()
    receipt = {
        "reissued_allowlist": str(OUT_PATH),
        "reissued_allowlist_sha256": digest,
        "reissued_allowlist_bytes": len(data),
        "roster_file_sha256": ROSTER_FILE_SHA256,
        "source_key_roster_sha256": pin,
        "chunk_count": len(objects),
        "chunk_body_bytes": total,
        "lost_original_pin": "84e0e05abb0febfe80cfaa20e674aaa29ca6821e822a0c5bb43337dc19982fac",
    }
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
