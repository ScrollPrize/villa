"""Classify every crossing of a sign-ordered crossing set with a trained winding classifier.

Input: the crossings of a sign-solved store, inner fiber first by the sign solve
(``fiber_winding_labels --order sign``: a crossing set directory), and a trained run - a
``train`` run (``heads.pt``: MLP or pool transformer on pooled features) or a ``train_stream`` run (``model.pt``:
token-crop transformer). Both go through one pipeline: the native ``FiberCrossingStream`` reads the embedding once in
z slabs and fills pinned buffers on a background thread (pools or token crops, whichever the run was trained on),
while the GPU classifies the previous batch.

The crossing set states its kind by its classes: perpendicular crossings (``fiber_winding_labels --order sign``) or
parallel constraints (``--kind parallel``), each with a run trained on that kind. ``--gpu-pooling`` computes the
pooled features on ``--device`` instead of the CPU (vc_object_store built with CUDA): the CPU then only reads the
embedding and prepares the mask geometry, ahead of the GPU. One line a minute reports the crossings classified.

Output ``--out`` (npz), per classified crossing: ``row`` (the constraint-graph row), ``head`` (index into ``heads``), ``probability``
(the run's classes), ``predicted`` and ``distance`` - the winding stage's ``distance_override``: per predicted integer
winding distance d (every class but the last, open one) the separation in the solve's convention (perpendicular
d + 0.5 turns, parallel d), and NaN for the last class: a crossing classed farther keeps its sign constraint only, no
distance. No measured (lasagna) distance enters; a
solve with these distances uses no other source of distances (``constraint_distances``). A JSON summary with the
timing is printed.
"""
import argparse
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch

from dinovol_2.winding.crossings import Crossings
from dinovol_2.winding.dense_features import crossing_stream, level_placement

OFFSET = dict(perpendicular=0.5, parallel=0.0)  # the solve's separation of distance 0 (perpendicular half-turn offset)


class Classifier:
    """A trained run as one batch function: its stream features (pools or crops) -> logits of each crossing's head."""

    def __init__(self, run, heads, classes, device):
        """`classes`: the crossing set's; a ``train`` run has its own distance classes (``class_names``)."""
        run = Path(run)
        self.device, self.heads, self.class_names = device, heads, tuple(classes)
        if (run / 'heads.pt').exists():
            from dinovol_2.winding.train import trained_heads
            saved = torch.load(run / 'heads.pt', map_location=device, weights_only=False)
            if tuple(saved['heads']) != tuple(heads):
                raise SystemExit(f'{run}: heads {tuple(saved["heads"])} differ from the crossings\' {heads}')
            self.class_names = tuple(saved['classes'])
            self.masks, self.models = trained_heads(saved, device)
            stated = saved['settings']['features']  # re-saved weights list their feature directories
            features = json.loads((Path(stated[0] if isinstance(stated, list) else stated) / 'settings.json').read_text())
            self.kind, self.window, self.embedding = 'pools', features['window'], features['embedding']
        else:
            from dinovol_2.winding.train_stream import trained_model
            s, self.model = trained_model(run, len(heads), len(classes), device)
            if s.input != 'tokens':
                raise SystemExit(f'{run}: only token-crop runs stream (input {s.input})')
            self.kind, self.crop, self.sigma_tokens = 'crops', s.crop, s.sigma_tokens

    def stream_options(self):
        if self.kind == 'pools':
            return dict(masks=self.masks, window=self.window)
        return dict(crop=self.crop, sigma_tokens=self.sigma_tokens)

    def buffers(self, batch, channels):
        """Pinned host buffers of one batch: crossing indices and the stream's feature arrays."""
        pin = lambda shape, dtype: torch.empty(shape, dtype=dtype).pin_memory()
        if self.kind == 'pools':
            return pin((batch,), torch.int64), [pin((batch, len(self.masks), channels), torch.float32)]
        cells = self.crop ** 3
        return pin((batch,), torch.int64), [pin((batch, cells, channels), torch.int8),
                                            pin((batch, cells), torch.float32), pin((batch, cells, 6), torch.float32)]

    @torch.no_grad()
    def logits(self, features, head):
        """Logits (n, classes) of n crossings: `features` the filled host buffers cut to n, `head` (n,) indices."""
        d = self.device
        if self.kind == 'pools':
            # Training saw the pools as float16 (dense_features), so they are rounded the same way.
            x = features[0].to(d, non_blocking=True).reshape(len(head), -1).half().float()
            out = torch.empty(len(head), len(self.class_names), device=d)
            for k, name in enumerate(self.heads):
                at = head == k
                if at.any():
                    out[at] = self.models[name](x[at])
            return out
        from dinovol_2.winding.train_stream import crop_inputs
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return self.model(crop_inputs(*features, d), head).float()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('run', help='a train run (heads.pt) or train_stream run (model.pt)')
    parser.add_argument('--crossings', required=True, help='fiber_winding_labels --order sign output (directory)')
    parser.add_argument('--embedding', required=True, help='dinovol-embeddings/1 zarr of the scan the crossings are in')
    parser.add_argument('--volume', required=True, help='the scan the embedding was computed from (level placement)')
    parser.add_argument('--cache-dir', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch', type=int, help='crossings per batch (default: 4096 pools, 256 crops)')
    parser.add_argument('--workers', type=int, default=24, help='crossings computed in parallel')
    parser.add_argument('--reader-threads', type=int, default=8, help='threads decoding a slab')
    parser.add_argument('--slab-chunk-rows', type=int, default=8, help='chunk rows of window starts per slab')
    parser.add_argument('--gpu-pooling', action='store_true', help='pool the features on --device (CUDA build)')
    parser.add_argument('--limit', type=int, default=0, help='only the first N crossings (for timing)')
    args = parser.parse_args(argv)
    started = time.monotonic()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    crossings = Crossings.load(args.crossings)
    HEADS = crossings.heads
    classifier = Classifier(args.run, HEADS, crossings.classes, device)
    CLASSES = classifier.class_names
    embedding = args.embedding
    index = np.arange(args.limit or len(crossings))
    stream = crossing_stream(crossings, index, embedding=embedding,
                             placement=level_placement(embedding, args.volume, args.cache_dir),
                             workers=args.workers, reader_threads=args.reader_threads,
                             slab_chunk_rows=args.slab_chunk_rows,
                             cuda_device=device.index if args.gpu_pooling else -1, **classifier.stream_options())
    batch = args.batch or (4096 if classifier.kind == 'pools' else 256)
    heads = np.asarray(crossings.labels['head'], np.int64)
    probability = np.full((len(crossings), len(CLASSES)), np.nan, np.float32)
    opened = time.monotonic()

    # Background thread: the native stream fills a free set of pinned buffers (GIL released), the main thread
    # classifies it on the GPU; three sets rotate.
    free, filled = queue.Queue(), queue.Queue(2)
    for _ in range(3):
        free.put(classifier.buffers(batch, stream.channels))
    fill = stream.next_pools if classifier.kind == 'pools' else stream.next_crops
    def produce():
        try:
            while True:
                got, features = free.get()
                n = fill(got.numpy(), *[f.numpy() for f in features])
                filled.put((n, got, features) if n else None)
                if not n:
                    return
        except BaseException as error:  # noqa: BLE001 - re-raised on the main thread
            filled.put(error)
    threading.Thread(target=produce, daemon=True).start()
    done, waiting, gpu, reported = 0, 0.0, 0.0, opened
    while True:
        t = time.monotonic()
        item = filled.get()
        waiting += time.monotonic() - t
        if item is None:
            break
        if isinstance(item, BaseException):
            raise item
        n, got, features = item
        t = time.monotonic()
        rows = got[:n].numpy().copy()
        h = torch.from_numpy(heads[rows]).to(device, non_blocking=True)
        p = torch.softmax(classifier.logits([f[:n] for f in features], h), 1).cpu().numpy()
        gpu += time.monotonic() - t
        free.put((got, features))
        probability[rows] = p
        done += n
        if time.monotonic() - reported >= 60:
            reported = time.monotonic()
            print(json.dumps(dict(classified=done, of=int(len(index)), seconds=round(reported - opened))), flush=True)
    seconds = time.monotonic() - opened

    predicted = probability[index].argmax(1)
    distance = np.where(predicted < len(CLASSES) - 1, OFFSET[crossings.meta['kind']] + predicted, np.nan)
    np.savez(args.out, row=crossings.labels['row'][index], head=crossings.labels['head'][index],
             probability=probability[index], predicted=predicted, distance=distance, crossing=index,
             classes=np.array(CLASSES), heads=np.array(HEADS), run=np.array(str(args.run)))
    print(json.dumps(dict(run=str(args.run), features=classifier.kind, crossings=int(len(crossings)),
                          classified=int(done), predicted={c: int((predicted == k).sum()) for k, c in enumerate(CLASSES)},
                          seconds_open=round(opened - started, 1), seconds_stream=round(seconds, 1),
                          crossings_per_second=round(done / max(seconds, 1e-9)),
                          seconds_waiting_for_features=round(waiting, 1), seconds_classifying=round(gpu, 1),
                          stream_device_seconds=[round(x, 1) for x in getattr(stream, "device_seconds", ())])), flush=True)


if __name__ == '__main__':
    main()
