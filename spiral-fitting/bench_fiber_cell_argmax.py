"""Reproduce the fiber-selection comparison on public PHerc0139 predictions.

Run from the checkout with NumPy and numcodecs installed:
    python spiral-fitting/bench_fiber_cell_argmax.py
The original upstream commit must be present in the checkout. Downloads are
outside the measured region; no original data or credentials are embedded.
"""
import argparse
import ast
import concurrent.futures
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time
import tracemalloc
from urllib.request import urlopen

import numpy as np

from fiber_direction_samples import _cell_argmax

BASELINE = "9ee16ebed686ee367225fb700c64758f603a9459"
PREFIX = (
    "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
    "PHerc0139/representations/predictions/fibers/"
    "20260102150214-fibers-20260915212757-L1/"
    "PHerc0139-20260102150214-las-sd1-59ad8624"
)
CHANNELS = ("presence", "nx", "ny")
# 24 uniformly spaced entries from the first 1,000 published presence keys
# for chunk-z 75; each row has the three SHA-256 digests, in CHANNELS order.
# Verifies the actual compressed objects, not regenerated data.
CHUNKS = (
    ("75/10/19",
     "5847560403f24f74e127310466765dbd4b35b90df0eb69babdca2afa0ee7ef7d",
     "afc162becf1013a029b6eb92af1d4ea0978a0d94a50d39b1fff0673b7ac9bdb2",
     "22d51266033c7994c99c78606506f5fb032d18c225669e02db3d9851538d51e8"),
    ("75/13/22",
     "c32ff3d04b584aeb784823e96683a323f44aef06d4293286c4c8a15d330488d8",
     "88f8896a27bb41e49d11b6ad2fbb2d19d1c08482b9a92922688fad3aca051d93",
     "94de31b48c67527ae4f35947ef16647d311e004e0b730c76f7cc21b9a166c229"),
    ("75/15/24",
     "35aa9b61cd2a4193ca87f3442851b4ff40ae19a86e23e9529d6b063653f2faf5",
     "95529d434475d145408a40ac99ee009c9014d1d714de4f3947d8bdfbea77188b",
     "c59b540de80b281088392b11a7dacb2838ccb03e6326ec1f42892073e625e9a3"),
    ("75/17/14",
     "501b8137158b41bd3bbbd5a28467ad3aa047ab2c33c3f00cff5445e44077aa13",
     "158a18af8faae78c9ab8b15cc16d8f13a414fe64ecf6c450695519b5fa575b41",
     "a24298d9602a5276c1daf2215b719c34ae34a404a79e07b112f593e579230ad7"),
    ("75/18/28",
     "060ad1ca9f0e58328df19b66c658540c3a1ef551c1d6bf1cfb0296d68a28e138",
     "b6a11deda1da40aa707e952487092221297d70501da57bafa8706bede8e15b45",
     "b5196e93027d731fe36f9ac82df87b0a3b744a2f9c412ada90d033ca4ded906f"),
    ("75/20/11",
     "86ffc309c3c6d4a22cc5f554bbca0084cb39a883abed90893c4a37cdc830ae3d",
     "24a4a00e23da200939945a018c48fafb0d70894fc75e5a6790cde491237bafde",
     "6e46b6d4daab66f176ecba7ad558c32f9adbdc0be151fcf1300b9cf8ff7201bd"),
    ("75/21/23",
     "d9f55812c9b091b139ad4ff381ef9c5a9b8ab434a30d245a7784c09dc23ca840",
     "485c9e844be84e4db3a2e338ce30bc8901a27c7283ee967d498b693193dd9f7e",
     "c1a68318bff2ae0fb9fa58bcd567dca8b044b7a94c8e9cb3f66df7573fd5a3a7"),
    ("75/22/36",
     "1b3fada7bcd706e35ef1078bc40169bef4f5b9be93a3395d206e2eafb19da2ad",
     "ab077768616ad9444fd488666ba50255f4e487b2de2c3aa1df039abaca6f5b56",
     "eae5b474e6992a3980d9de9637d5552070888c0978d64d3b7167319ce4b7a85f"),
    ("75/24/16",
     "833ef22db48f5f1f79d1192747e74bf2049e1f5f438ed36be4eb0235f1781eec",
     "7623c063a9774486b88d32543b8f46cb161d2a7eaa55b27b941b5f8ef207ba51",
     "7195ca74a21c9de4ca73f159dd905164b449552cc8e9cc6ba5cc2e14a5b1dfab"),
    ("75/25/27",
     "e092c46a94c1c598881727070867845c3b0c42f309e059d4fe1c963590eecb6c",
     "e5993120ed69cccd82760dfc4ce4fe92b027b6351b0a19378a5a8fd3d06bac0a",
     "946df047fcca5fe4081fc3d4fba6d537003aea93cb299bee524165deaaddeefe"),
    ("75/26/36",
     "5f7c2b0b6e997dfe414d4c2df689cd2a4e41aebdd8fca52afd415c7683198bec",
     "c64c240509c3458f2d7831ef9410b350d08f45d89b4941c4865a826c64b61b7c",
     "825a3dcb57a0f97771ca452a791e7ce0b342693a1ad6c20c657077bc516648e0"),
    ("75/27/41",
     "9d3a3de5dcbf5b9093b25cb209079cb60352fbc1dbe1576890c5598f290aaa75",
     "40fda624e6c4e65618a63466d75592c19c8656d041eb84f2f009dc88c7ba7897",
     "94fc77ff6fd0bcee0f233505c93acff1b7fa13a76ac4b77684f8c0a34d0158b3"),
    ("75/28/7",
     "70fd621c887ce4828ba6aeac282d92c96fcc6288bd340f7e0e71df615c274b7f",
     "42a6fb3e1549f4e517c7ee9ed69c352d28938e090315af8d178ee9ce990f5195",
     "15561d141187170b284ed4c396fc3953345176321d68da6d0bea590a12dbc697"),
    ("75/30/11",
     "a07cbd44549d43d2f287fa1786236ebde70afcd24e57e189c0a34408152c6bfa",
     "b88e4d99a409f5c877de51b0c64b66217b2e952917e5ad94bdfccfd1f47dd244",
     "603605804580aabcab31415e38a66ea49fb098834a6f8255020dfea4ba6ace14"),
    ("75/31/16",
     "006fd7211cd275fd60a6a1fe4ca694213c064f8b368b34639f5171d39948f26b",
     "8084070b9492dc8ffe15c10b75d54bcc8194652fb9a71d316d388b0e817f6610",
     "0dc7a7d7ab4a7a4d30e07af2f4fb8e17879ce954fc62b9ff63bca09914c77dcc"),
    ("75/32/19",
     "ca54d03a95dcf46617fbeb26db38f5b0bdfb5f0708b926115ab9561e50e39d7e",
     "99008688879cda52012ff13e3636381937707a424d4f5e210bf8224f9a993d88",
     "135ecaa153830ea8fb84268626fe794008773ace8c5e3b6d59500fe5b10b01d3"),
    ("75/33/22",
     "b9ee5b699ce61293f3a6adef377b45bf3e600d3c37ee73c2c23f3cdaa2ba9a45",
     "b8097e1e97f31ad097d7e69441cfa4be6a5b911ea2f24a395045c34600161e9a",
     "5c2a540e28c112b77c4ad44630bdcef994d4c3a5284708f633460e1eb0a814a0"),
    ("75/34/27",
     "5e6ad7da4821400e6b3661536baa03ba4351e90091727550f7547ab0a1a68a0b",
     "8adf63b864e09f1d5acf08adc26f3d152766df5800d3d8f28c70651f4867fb4c",
     "d6309ae1df33799d6c2c68bfd7d76a78a6859f1178556264b5d15046b21ea5dc"),
    ("75/35/32",
     "688139829de1342ba609166ca376013e68d90e0f10136939c9f9626795ecc960",
     "b908232c364aa2ab9d19ff8d75b2c088b5b22d01e59f77633dca4fc096d75f8d",
     "d398bc38340bae8e43f7917b939de48ab84c9829f96eb35cca0118657d2a949c"),
    ("75/36/39",
     "ea57fe56ff1bab2f484ee127511aed865907f1edc185331575a2e022a77f53fa",
     "0f740b26c42964b3e4ffc384e3b3146c612f41f0e47f8886b7061888837f4cbd",
     "70cefd8b9cbe965487a6c07a31e29f6579468e9c7252a3b48f488dc9bd91b6bd"),
    ("75/38/11",
     "58431865ca8b812fd172c096bd8519d29d8c5868555e38fbd4ae278d50b076f4",
     "02a1528614fba0544b56a0789edf1ab0f5ad64b224396f8d7119a595cad58abc",
     "90942e66b9d0e3d7669b9512db28d5b67b43196c18e8e35685163f9e18ec9753"),
    ("75/39/21",
     "415012b90e05d1a43e18e9ef20b783cb74eb587497b5b88a4b557bc2c054c0d5",
     "0bd06ba7ac8ae7748d4ac4a5b972a65f69fdb3ab149e84540f2221916ae4ac57",
     "9875e0f157e7279421746d2938771af3d3b326724bbaad90137d8800607906fc"),
    ("75/40/34",
     "0a67887d3218fb0288ed2ff03a452cf2b41059d075edd80bfa56621ac852a822",
     "3af8a2be669c9d3c04c627ab1b741aac97e7ea8c7f6b1f68954ae55f737bca39",
     "82d9161b73158ea128012b02a9ecabb52af63a97e34ef31a6a844db727e32b51"),
    ("75/42/29",
     "cc58327fb9b67a630e163d817d7ac0128dde9f08dd63ff62d73d3e8eb09bceb9",
     "04fa838e37017e8b396c2fc806c918dfc3732b0991d0cb329d46260059781d1a",
     "e78cf46fa7d4cafbb454f07974367be9628440a0543e809742f6a294ddcf5c95"),
)
EXPECTED = {
    False: (103069, "46da5245a2b2fa4bf628d6379c94a33e19445b8dc6131aa76cc8df75530b3463"),
    True: (57581, "43d276fb2844335738979047496b561a42777f2e05365327363abdf69b30b7e8"),
}


def baseline():
    repo = Path(__file__).resolve().parents[1]
    source = subprocess.check_output(
        ["git", "show", BASELINE + ":spiral-fitting/fiber_direction_samples.py"],
        cwd=repo, text=True)
    node = next(n for n in ast.parse(source).body
                if isinstance(n, ast.FunctionDef) and n.name == "_cell_argmax")
    namespace = {"np": np}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "<upstream>", "exec"), namespace)
    return namespace["_cell_argmax"]


def decode(blob):
    try:
        from numcodecs import Blosc
    except ImportError:
        # Standalone benchmark fallback for minimal Linux CPU environments.
        import ctypes
        from ctypes.util import find_library

        library = find_library("blosc")
        if library is None:
            raise RuntimeError("Install numcodecs, or use a system with libblosc")
        lib = ctypes.CDLL(library)
        decompress = lib.blosc_decompress_ctx
        decompress.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        decompress.restype = ctypes.c_int
        buffer = ctypes.create_string_buffer(64 ** 3)
        if decompress(blob, buffer, len(buffer), 1) != len(buffer):
            raise ValueError("Unexpected decoded chunk size")
        return buffer.raw
    return Blosc().decode(blob)


def load_chunk(row, cache):
    index, *hashes = row
    arrays = []
    for channel, expected_hash in zip(CHANNELS, hashes):
        path = cache / expected_hash
        if path.exists():
            blob = path.read_bytes()
        else:
            with urlopen(f"{PREFIX}_{channel}.ome.zarr/3/{index}", timeout=60) as response:
                blob = response.read()
        if hashlib.sha256(blob).hexdigest() != expected_hash:
            raise ValueError(f"Input changed or corrupt: {channel}/{index}")
        if not path.exists():
            path.write_bytes(blob)
        values = np.frombuffer(decode(blob), dtype=np.uint8).reshape(64, 64, 64)
        arrays.append(values)
    return np.array(index.split("/"), dtype=np.int64) * 64, *arrays


def samples(fn, chunk, clipped):
    origin, presence, nx, ny = chunk
    begin = origin + ([13, 0, 0] if clipped else [0, 0, 0])
    end = origin + ([47, 64, 64] if clipped else [64, 64, 64])
    indices, coords = fn(presence, origin, 2, 160, begin, end)
    return (coords.astype("<f4") * 2, nx.reshape(-1)[indices],
            ny.reshape(-1)[indices], presence.reshape(-1)[indices])


def run(old, chunks, clipped, repetitions):
    digest = hashlib.sha256()
    count = 0
    for chunk in chunks:
        a = samples(old, chunk, clipped)
        b = samples(_cell_argmax, chunk, clipped)
        for x, y in zip(a, b):
            np.testing.assert_array_equal(x, y)
            digest.update(x.tobytes())
        count += len(a[0])
    if (count, digest.hexdigest()) != EXPECTED[clipped]:
        raise AssertionError("Pinned selection result did not reproduce")
    print(f"{'Clipped' if clipped else 'Full'} ROI: {count:,} samples; exact match",
          flush=True)

    def batch(fn):
        for chunk in chunks:
            samples(fn, chunk, clipped)

    functions = [("baseline", old), ("patched", _cell_argmax)]
    timings = {name: [] for name, _ in functions}
    for _ in range(3):
        for _, fn in functions:
            batch(fn)
    for repeat in range(repetitions):
        order = functions if repeat % 2 == 0 else functions[::-1]
        for name, fn in order:
            start = time.perf_counter()
            batch(fn)
            timings[name].append((time.perf_counter() - start) * 1000)
    for name, fn in functions:
        tracemalloc.start()
        batch(fn)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        t = timings[name]
        print(json.dumps({"implementation": name, "mean_ms": np.mean(t),
                          "p50_ms": np.median(t), "p95_ms": np.quantile(t, .95),
                          "peak_traced_MiB": peak / 1024**2}), flush=True)
    print("Median speedup:", np.median(timings["baseline"]) / np.median(timings["patched"]),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".fiber-benchmark-cache"))
    parser.add_argument("--repetitions", type=int, default=12)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    args.cache.mkdir(parents=True, exist_ok=True)
    print("Python", platform.python_version(), "NumPy", np.__version__, flush=True)
    print("Downloading and verifying 24 public PHerc0139 fiber chunks...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        chunks = list(executor.map(lambda row: load_chunk(row, args.cache), CHUNKS))
    old = baseline()
    for clipped in (False, True):
        run(old, chunks, clipped, args.repetitions)


if __name__ == "__main__":
    main()
