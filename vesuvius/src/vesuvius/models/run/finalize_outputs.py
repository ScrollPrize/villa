import numpy as np
import os
from dataclasses import dataclass
from typing import Optional
from tqdm.auto import tqdm
import argparse
import shutil
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from vc_reader.reader import ObjectStore, ZarrWriter, open_zarr
from vesuvius.utils.io.zarr_utils import wait_for_zarr_creation
from vesuvius.utils.k8s import get_tqdm_kwargs
from vesuvius.utils.cli import HyphenUnderscoreParser


@dataclass
class FinalizeConfig:
    """Bundle all finalization parameters."""
    mode: str = "binary"           # "binary" or "multiclass"
    threshold: Optional[float] = None  # None=probabilities; float in (0,1)=binarize at that probability
    is_multi_task: bool = False
    target_info: Optional[dict] = None


def _is_constant(logits_np):
    """`np.allclose(logits_np, logits_np.flat[0], rtol=1e-6)` and whether every value is finite.

    allclose builds several arrays as large as the chunk. For floats the test it applies
    to each value, |x - first| <= atol + rtol * |first|, holds for everything between
    two values it holds for (the rounded difference grows with x), so asking it about
    the minimum and the maximum gives the same answer. A NaN anywhere makes both NaN,
    which fails, as it does in allclose.
    """
    first_value = logits_np.flat[0]
    if logits_np.dtype.kind != 'f':
        return bool(np.allclose(logits_np, first_value, rtol=1e-6)), False
    extremes = np.array([logits_np.min(), logits_np.max()], dtype=logits_np.dtype)
    return bool(np.allclose(extremes, first_value, rtol=1e-6)), bool(np.isfinite(extremes).all())


def _softmax_foreground(logits_np, all_finite):
    """Channel 1 of the softmax over the channels of `logits_np`, as (1, Z, Y, X).

    For two finite channels the general expression exp(l - max) / sum(exp(l - max))
    has one term equal to exp(0) = 1 and the other equal to e = exp(-|l1 - l0|), so
    the foreground is 1 / (1 + e) where channel 1 is the maximum and e / (1 + e)
    elsewhere. Those are the same floating-point operations on the same values, so
    the result is identical, with one exp per voxel instead of two and without the
    (2, Z, Y, X) temporaries. (1 / (1 + exp(l0 - l1)) everywhere would be shorter but
    rounds differently where channel 0 wins, which can move a uint8 by one.)
    """
    if logits_np.shape[0] != 2 or not all_finite:
        exp_logits = np.exp(logits_np - np.max(logits_np, axis=0, keepdims=True))
        softmax = exp_logits / np.sum(exp_logits, axis=0, keepdims=True)
        return softmax[1:2]

    difference = logits_np[1:2] - logits_np[0:1]
    foreground_wins = difference >= 0
    other = np.abs(difference, out=difference)
    np.negative(other, out=other)
    np.exp(other, out=other)                   # exp(min - max); the maximum's term is 1
    total = other + other.dtype.type(1)
    np.divide(other, total, out=other)         # foreground where channel 0 is the maximum
    np.divide(other.dtype.type(1), total, out=total)
    np.copyto(other, total, where=foreground_wins)
    return other


def apply_finalization(logits_np, num_classes, config: FinalizeConfig):
    """
    Apply softmax + mode logic to normalized logits, producing uint8 output.

    Pure function (no I/O).

    Args:
        logits_np: float32 array (C, Z, Y, X) of normalized logits
        num_classes: number of classes (C dimension)
        config: FinalizeConfig with mode/threshold/multi-task settings

    Returns:
        (output_uint8, is_empty) — finalized uint8 array or (None, True) for empty chunks
    """
    # Check if this is an empty chunk (all values are the same)
    is_empty, all_finite = _is_constant(logits_np)

    if is_empty:
        return None, True

    # Blending leaves voxels no patch covered at logits exactly 0 in every
    # channel. With two or more channels softmax made those p = 0.5 (and
    # foreground at thresholds below 0.5), the halo of #1114 / #1875; write them
    # as background. One channel is a sigmoid logit, where 0 is a valid value.
    uncovered = np.all(logits_np == 0, axis=0) if logits_np.shape[0] >= 2 else None

    mode = config.mode
    threshold = config.threshold
    is_multi_task = config.is_multi_task
    target_info = config.target_info

    # Convert probability threshold to a raw-logit cutoff: sigmoid(x) > T  <=>  x > ln(T/(1-T)).
    # This also works for 2-class softmax, where p_fg > T  <=>  logit[1] - logit[0] > ln(T/(1-T)).
    if threshold is not None:
        if not (0.0 < threshold < 1.0):
            raise ValueError(f"threshold must be in (0, 1), got {threshold}")
        logit_cutoff = float(np.log(threshold / (1.0 - threshold)))
    else:
        logit_cutoff = None

    if mode == "binary":
        if is_multi_task and target_info:
            target_results = []
            for target_name, info in sorted(target_info.items(), key=lambda x: x[1]['start_channel']):
                start_ch = info['start_channel']
                end_ch = info['end_channel']
                target_logits = logits_np[start_ch:end_ch]
                if target_logits.shape[0] == 1:
                    logits = target_logits[0].astype(np.float32)
                    if logit_cutoff is not None:
                        target_results.append((logits > logit_cutoff).astype(np.float32))
                    else:
                        target_results.append(1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20))))
                elif logit_cutoff is not None:
                    binary_mask = (target_logits[1] - target_logits[0] > logit_cutoff).astype(np.float32)
                    target_results.append(binary_mask)
                else:
                    target_results.append(_softmax_foreground(target_logits, all_finite)[0])
            output_data = np.stack(target_results, axis=0)
        elif num_classes == 1:
            # Single-channel logits: interpret channel as foreground logit.
            logits = logits_np[0].astype(np.float32)
            if logit_cutoff is not None:
                output_data = (logits > logit_cutoff).astype(np.float32)[np.newaxis, ...]
            else:
                probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
                output_data = probs[np.newaxis, ...]
        else:
            if logit_cutoff is not None:
                binary_mask = (logits_np[1] - logits_np[0] > logit_cutoff).astype(np.float32)
                output_data = binary_mask[np.newaxis, ...]
            else:
                output_data = _softmax_foreground(logits_np, all_finite)
    else:  # multiclass
        # Quantise on fixed, chunk-independent scales: the class index is
        # written raw and the softmax probabilities use the same [0, 1] ->
        # [0, 255] scale as the binary path, so a byte means the same thing in
        # every chunk of the volume. The previous code min-max rescaled the
        # concatenated [softmax, argmax] array per chunk, so the largest class
        # index present in a chunk set the scale: class 1 and class 3 both
        # landed on 255 in their own chunks, a probability of 1.0 was stored
        # as 85 in one chunk and 255 in the next, and the encoding jumped at
        # every chunk boundary (#1432).
        if num_classes > 256:
            raise ValueError(
                f"multiclass finalization stores the class index as uint8; got {num_classes} classes"
            )
        argmax = np.argmax(logits_np, axis=0).astype(np.uint8)
        argmax = argmax[np.newaxis, ...]
        if threshold is not None:
            # In multiclass the CLI only allows the bare-flag form (arrives as 0.5); emit argmax only.
            output_np = argmax
        else:
            exp_logits = np.exp(logits_np - np.max(logits_np, axis=0, keepdims=True))
            softmax = exp_logits / np.sum(exp_logits, axis=0, keepdims=True)
            softmax_u8 = np.clip(np.rint(softmax * 255.0), 0, 255).astype(np.uint8)
            output_np = np.concatenate([softmax_u8, argmax], axis=0)
        if uncovered is not None:
            output_np[:, uncovered] = 0

        # Empty chunks were caught above; skip a finalized chunk only when
        # every byte is identical, which is what the old path did after scaling.
        if np.all(output_np == output_np.flat[0]):
            return None, True
        return output_np, False

    output_np = np.clip(output_data * 255.0, 0, 255).astype(np.uint8)
    if uncovered is not None:
        output_np[:, uncovered] = 0
    return output_np, False


def compute_finalized_shape(spatial_shape, num_classes, config: FinalizeConfig):
    """
    Compute the output shape for finalized data based on mode/threshold.

    Args:
        spatial_shape: (Z, Y, X) spatial dimensions
        num_classes: number of input classes
        config: FinalizeConfig with mode/threshold/multi-task settings

    Returns:
        Output shape tuple (C_out, Z, Y, X)
    """
    mode = config.mode
    threshold = config.threshold is not None
    is_multi_task = config.is_multi_task
    target_info = config.target_info

    if mode == "binary":
        if is_multi_task and target_info:
            num_targets = len(target_info)
            return (num_targets, *spatial_shape)
        else:
            return (1, *spatial_shape)
    else:  # multiclass
        if threshold:
            return (1, *spatial_shape)
        else:
            return (num_classes + 1, *spatial_shape)


def chunks_with_input(input_path, input_store, output_chunks, config: FinalizeConfig):
    """Spatial indices of the output chunks that overlap a chunk stored in the input array.

    Every other output chunk reads nothing but the input's fill value (blending fills with
    0). When finalization skips such a chunk as empty, as it does for any finite fill value,
    visiting only these chunks writes the same output; a `--bbox` run's merged logits have
    the shape of the whole volume but store only the region's chunks. One listing of the
    input store, no chunk data read. Returns None, meaning visit every chunk, when the fill
    value would not be skipped or the store cannot be listed completely.
    """
    num_classes = input_store.shape[0]
    fill = input_store.fill_value
    if fill is None:
        return None
    fill_chunk = np.full((num_classes, 1, 1, 1), fill, dtype=input_store.dtype)
    with np.errstate(invalid='ignore'):  # a NaN fill warns when cast to uint8
        if not apply_finalization(fill_chunk, num_classes, config)[1]:
            return None

    def fail(error):
        raise error

    try:
        if os.path.isdir(input_path):  # the store's local listing stops silently at a directory it cannot read
            for _ in os.walk(input_path, onerror=fail):
                pass
        stored = ZarrWriter.open(input_path).stored_chunks()
    except Exception as e:
        print(f"Could not list the chunks stored in {input_path} ({type(e).__name__}: {e}); visiting every chunk")
        return None
    with_input = set()
    for index in stored:
        spans = []
        for i, c, o, n in zip(index[1:], input_store.chunks[1:], output_chunks, input_store.shape[1:]):
            start, stop = i * c, min((i + 1) * c, n)
            spans.append(range(start // o, (stop - 1) // o + 1))
        with_input.update(product(*spans))
    return with_input


# --- Worker Process State ---
_worker_state = {}


def _init_worker(input_path, output_path):
    """Open the input and output stores once per worker process.

    `process_chunk` reuses them for every chunk the worker handles instead of
    reading both stores' metadata again per chunk.
    """
    _worker_state.update({
        'input_path': input_path,
        'output_path': output_path,
        # The worker pool already reads chunks in parallel.
        'input_store': open_zarr(input_path, threads=1),
        'output_store': ZarrWriter.open(output_path, skip_empty=True),
    })


def process_chunk(chunk_info, input_path, output_path, mode, threshold, num_classes, spatial_shape, output_chunks, is_multi_task=False, target_info=None):
    """
    Process a single chunk of the volume in parallel.

    Args:
        chunk_info: Dictionary with chunk boundaries and indices
        input_path: Path to input zarr
        output_path: Path to output zarr
        mode: Processing mode ("binary" or "multiclass")
        threshold: Optional probability cutoff in (0,1); None emits probabilities
        num_classes: Number of classes in input
        spatial_shape: Spatial dimensions of the volume (Z, Y, X)
        output_chunks: Chunk size for output
        is_multi_task: Whether this is a multi-task model
        target_info: Dictionary with target information for multi-task models
    """
    
    chunk_idx = chunk_info['indices']
    
    spatial_slices = tuple(
        slice(idx * chunk, min((idx + 1) * chunk, shape_dim))
        for idx, chunk, shape_dim in zip(chunk_idx, output_chunks[1:], spatial_shape)
    )
    
    if _worker_state.get('input_path') == input_path and _worker_state.get('output_path') == output_path:
        input_store = _worker_state['input_store']
        output_store = _worker_state['output_store']
    else:
        # Called outside a pool set up by _init_worker (or for other stores): open them here.
        # The worker pool already reads chunks in parallel.
        input_store = open_zarr(input_path, threads=1)
        output_store = ZarrWriter.open(output_path, skip_empty=True)

    input_slice = (slice(None),) + spatial_slices
    logits_np = input_store[input_slice]

    config = FinalizeConfig(
        mode=mode,
        threshold=threshold,
        is_multi_task=is_multi_task,
        target_info=target_info,
    )
    output_np, is_empty = apply_finalization(logits_np, num_classes, config)

    if is_empty:
        return {'chunk_idx': chunk_idx, 'processed_voxels': 0, 'empty': True}

    output_slice = (slice(None),) + spatial_slices
    output_store[output_slice] = output_np
    return {'chunk_idx': chunk_idx, 'processed_voxels': np.prod(output_np.shape)}


def finalize_logits(
    input_path: str,
    output_path: str,
    mode: str = "binary",  # "binary" or "multiclass"
    threshold: Optional[float] = None,  # None=probabilities; float in (0,1)=binarize at that probability (multiclass: any non-None => argmax)
    delete_intermediates: bool = False,  # If True, will delete the input logits after processing
    chunk_size: tuple = None,  # Optional custom chunk size for output
    num_workers: int = None,  # Number of worker processes to use
    verbose: bool = True,
    num_parts: int = 1,  # Number of parts to split processing into
    part_id: int = 0  # Part ID for this process (0-indexed)
):
    """
    Process merged logits and apply softmax/argmax to produce final outputs.

    Args:
        input_path: Path to the merged logits Zarr store
        output_path: Path for the finalized output Zarr store
        mode: "binary" (2 channels) or "multiclass" (>2 channels)
        threshold: Optional probability cutoff in (0,1); None emits probabilities
        delete_intermediates: Whether to delete input logits after processing
        chunk_size: Optional custom chunk size for output (Z,Y,X)
        num_workers: Number of worker processes to use for parallel processing
        verbose: Print progress messages
        num_parts: Number of parts to split the finalization process into
        part_id: Part ID for this process (0-indexed). Used for Z-axis partitioning
    """
    tqdm_kwargs = get_tqdm_kwargs()
    if not verbose:
        tqdm_kwargs['disable'] = True

    
    if num_workers is None:
        num_workers = max(1, mp.cpu_count() // 2)
    
    print(f"Using {num_workers} worker processes")

    # Add partitioning information
    if num_parts > 1:
        print(f"Partitioned finalization: Processing part {part_id}/{num_parts}")

    threshold_enabled = threshold is not None

    print(f"Opening input logits: {input_path}")
    print(f"Mode: {mode}, Threshold: {threshold if threshold_enabled else 'off'}")
    input_store = open_zarr(input_path)
    
    input_shape = input_store.shape
    num_classes = input_shape[0]
    spatial_shape = input_shape[1:]  # (Z, Y, X)
    
    # Check for multi-task metadata
    is_multi_task = False
    target_info = None
    if hasattr(input_store, 'attrs'):
        is_multi_task = input_store.attrs.get('is_multi_task', False)
        target_info = input_store.attrs.get('target_info', None)
    
    # Verify we have the expected number of channels based on mode
    print(f"Input shape: {input_shape}, Num classes: {num_classes}")
    if is_multi_task:
        print(f"Multi-task model detected with targets: {list(target_info.keys()) if target_info else 'None'}")
    
    if mode == "binary":
        if is_multi_task and target_info:
            # For multi-task binary, each target should have 2 channels
            expected_channels = sum(info['out_channels'] for info in target_info.values())
            if num_classes != expected_channels:
                raise ValueError(f"Multi-task binary mode expects {expected_channels} total channels, but input has {num_classes} channels.")
        elif num_classes not in (1, 2):
            raise ValueError(f"Binary mode expects 1 or 2 channels, but input has {num_classes} channels.")
        elif num_classes == 1:
            print("Detected single-channel binary logits. Using sigmoid finalization (or thresholded mask with --threshold).")
    elif mode == "multiclass" and num_classes < 2:
        raise ValueError(f"Multiclass mode expects at least 2 channels, but input has {num_classes} channels.")
    
    if chunk_size is None:
        try:
            src_chunks = input_store.chunks
            # Input chunks include class dimension - extract spatial dimensions
            output_chunks = src_chunks[1:]
            if verbose:
                print(f"Using input chunk size: {output_chunks}")
        except:
            raise ValueError("Cannot determine input chunk size. Please specify --chunk_size.")
    else:
        output_chunks = chunk_size
        if verbose:
            print(f"Using specified chunk size: {output_chunks}")
    
    if mode == "binary":
        if is_multi_task and target_info:
            # For multi-task binary, output one channel per target
            num_targets = len(target_info)
            output_shape = (num_targets, *spatial_shape)  # One mask per target
            if threshold_enabled:
                print(f"Output will have {num_targets} channels: [" + ", ".join(f"{k}_binary_mask" for k in sorted(target_info.keys())) + "]")
            else:
                print(f"Output will have {num_targets} channels: [" + ", ".join(f"{k}_softmax_fg" for k in sorted(target_info.keys())) + "]")
        else:
            if num_classes == 1:
                output_shape = (1, *spatial_shape)
                if threshold_enabled:
                    print("Output will have 1 channel: [binary_mask_from_logit]")
                else:
                    print("Output will have 1 channel: [sigmoid_fg]")
            else:
                output_shape = (1, *spatial_shape)
                if threshold_enabled:
                    print("Output will have 1 channel: [binary_mask]")
                else:
                    print("Output will have 1 channel: [softmax_fg]")
    else:  # multiclass
        if threshold_enabled:
            # If threshold is provided for multiclass, only save the argmax
            output_shape = (1, *spatial_shape)
            print("Output will have 1 channel: [argmax]")
        else:
            # For multiclass, we'll output num_classes channels (all softmax values)
            # Plus 1 channel for the argmax
            output_shape = (num_classes + 1, *spatial_shape)
            print(f"Output will have {num_classes + 1} channels: [softmax_c0...softmax_cN, argmax]")

    output_chunks = (1, *output_chunks)  # Chunk each channel separately

    # --- Create or Open Output Array ---
    if part_id == 0:
        # Part 0 creates the array
        print(f"Creating output store: {output_path}")
        print(f"  Shape: {output_shape}, Chunks: {output_chunks}")

        # Compression level is 1 because we're only using this for mostly empty chunks
        output_store = ZarrWriter.create(
            output_path,
            shape=output_shape,
            chunks=output_chunks,
            dtype=np.uint8,
            cname='zstd',
            level=1,
            shuffle=1,
            overwrite=True,
            skip_empty=True,
        )
    else:
        # Other parts wait for part 0 to create the array, then open it in r+ mode
        print(f"Waiting for part 0 to create output array...")

        wait_for_zarr_creation(output_path, verbose=verbose, part_id=part_id)

        print(f"Array found! Opening in r+ mode for part {part_id}")

        # Open existing array in r+ mode (no need to specify shape/chunks)
        output_store = ZarrWriter.open(output_path, skip_empty=True)

    def get_chunk_indices(shape, chunks):
        # For each dimension, calculate how many chunks we need
        # Skip first dimension (channels)
        spatial_shape = shape[1:]
        spatial_chunks = chunks[1:]
        
        # Generate all combinations of chunk indices
        from itertools import product
        chunk_counts = [int(np.ceil(s / c)) for s, c in zip(spatial_shape, spatial_chunks)]
        chunk_indices = list(product(*[range(count) for count in chunk_counts]))
        
        # list of dicts with indices for each chunk
        # Each dict will have 'indices' key with the chunk indices
        # we pass these to the worker functions
        chunks_info = []
        for idx in chunk_indices:
            chunks_info.append({'indices': idx})
        
        return chunks_info

    # --- Calculate Z-range for this part ---
    all_chunk_infos = get_chunk_indices(input_shape, output_chunks)

    if num_parts > 1:
        total_z = spatial_shape[0]  # Z dimension
        z_start = (part_id * total_z) // num_parts
        z_end = ((part_id + 1) * total_z) // num_parts
        print(f"Part {part_id} processing Z-range: {z_start} to {z_end} (out of {total_z})")

        # Filter chunks to only include those intersecting with this Z-range
        chunk_infos = []
        for chunk_info in all_chunk_infos:
            z_idx, y_idx, x_idx = chunk_info['indices']
            # Calculate actual Z coordinates for this chunk
            chunk_z_start = z_idx * output_chunks[1]  # output_chunks[1] is Z chunk size
            chunk_z_end = min(chunk_z_start + output_chunks[1], spatial_shape[0])

            # Check if chunk intersects with our Z-range
            if chunk_z_end > z_start and chunk_z_start < z_end:
                chunk_infos.append(chunk_info)

        print(f"Filtered to {len(chunk_infos)} chunks for part {part_id} (from {len(all_chunk_infos)} total)")
    else:
        chunk_infos = all_chunk_infos

    total_chunks = len(chunk_infos)
    config = FinalizeConfig(mode=mode, threshold=threshold, is_multi_task=is_multi_task, target_info=target_info)
    # Every part would list the whole store, so parts read each of their chunks instead.
    with_input = chunks_with_input(input_path, input_store, output_chunks[1:], config) if num_parts == 1 else None
    if with_input is not None:
        chunk_infos = [chunk_info for chunk_info in chunk_infos if chunk_info['indices'] in with_input]
        print(f"{len(chunk_infos)} of the {total_chunks} chunks overlap chunks stored in the input; "
              f"the rest hold only its fill value and are counted as empty without being read")
    print(f"Processing data in {len(chunk_infos)} chunks using {num_workers} worker processes...")
    
    # main processing function with partial application of common arguments
    # This allows us to pass only the chunk_info to the worker function
    # and keep the other parameters fixed
    process_chunk_partial = partial(
        process_chunk,
        input_path=input_path,
        output_path=output_path,
        mode=mode,
        threshold=threshold,
        num_classes=num_classes,
        spatial_shape=spatial_shape,
        output_chunks=output_chunks,
        is_multi_task=is_multi_task,
        target_info=target_info
    )
    
    total_processed = 0
    empty_chunks = total_chunks - len(chunk_infos)
    with ProcessPoolExecutor(max_workers=num_workers, initializer=_init_worker,
                             initargs=(input_path, output_path)) as executor:

        future_to_chunk = {executor.submit(process_chunk_partial, chunk): chunk for chunk in chunk_infos}
        
        from concurrent.futures import as_completed
        for future in tqdm(
            as_completed(future_to_chunk),
            total=len(chunk_infos),
            desc="Processing Chunks",
            **tqdm_kwargs,
        ):
            try:
                result = future.result()
                if result.get('empty', False):
                    empty_chunks += 1
                else:
                    total_processed += result['processed_voxels']
            except Exception as e:
                print(f"Error processing chunk: {e}")
                raise e
    
    print(f"\nOutput processing complete. Processed {total_chunks - empty_chunks} chunks, skipped {empty_chunks} empty chunks ({empty_chunks/total_chunks:.2%}).")

    # Only part 0 updates metadata to avoid conflicts
    if part_id == 0:
        try:
            output_store.attrs.update(input_store.attrs)

            output_store.attrs['processing_mode'] = mode
            output_store.attrs['threshold_applied'] = threshold
            output_store.attrs['empty_chunks_skipped'] = empty_chunks
            output_store.attrs['total_chunks'] = total_chunks
            output_store.attrs['empty_chunk_percentage'] = float(empty_chunks/total_chunks) if total_chunks > 0 else 0.0
        except Exception as e:
            print(f"Warning: Failed to copy metadata: {e}")
    elif verbose:
        print(f"Part {part_id} skipping metadata update (handled by part 0)")

    if delete_intermediates and num_parts == 1:
        # Only delete intermediates when not using partitioning
        print(f"Deleting intermediate logits: {input_path}")
        try:
            if input_path.startswith('s3://'):
                if ObjectStore(input_path).remove_all():
                    print(f"Successfully deleted intermediate logits (remote path)")
            elif os.path.exists(input_path):
                shutil.rmtree(input_path)
                print(f"Successfully deleted intermediate logits (local path)")
        except Exception as e:
            print(f"Warning: Failed to delete intermediate logits: {e}")
            print(f"You may need to delete them manually: {input_path}")
    elif delete_intermediates and num_parts > 1:
        print(f"Skipping intermediate deletion in partitioned mode. Delete manually after all parts complete: {input_path}")

    print(f"Final output saved to: {output_path}")


# --- Shared CLI helpers ---
def add_threshold_arguments(parser):
    """Register the shared `--threshold` / `--threshold_value` arguments on an argparse parser.

    - `--threshold` toggles thresholding on (default cutoff = 0.5).
    - `--threshold_value T` overrides the cutoff (must be in (0, 1)); requires --threshold.
    """
    parser.add_argument('--threshold', dest='threshold', action='store_true',
                        help='Binarize the probability map (default cutoff 0.5). '
                             'In multiclass mode this emits the argmax channel.')
    parser.add_argument('--threshold_value', type=float, default=None,
                        help='Override the probability cutoff used by --threshold '
                             '(float in (0, 1)). Binary mode only.')


def resolve_threshold(parser, args):
    """Validate --threshold / --threshold_value and return the effective Optional[float] cutoff.

    Returns None if thresholding is disabled, else a float in (0, 1) (0.5 if no override).
    Calls parser.error on invalid combinations.
    """
    if args.threshold_value is not None and not args.threshold:
        parser.error("--threshold_value requires --threshold")
    if args.threshold_value is not None and not (0.0 < args.threshold_value < 1.0):
        parser.error(f"--threshold_value must be in (0, 1), got {args.threshold_value}")
    if args.mode == 'multiclass' and args.threshold_value is not None:
        parser.error("--threshold_value is not applicable in multiclass mode (argmax ignores the cutoff)")
    if not args.threshold:
        return None
    return args.threshold_value if args.threshold_value is not None else 0.5


# --- Command Line Interface ---
def build_parser() -> argparse.ArgumentParser:
    """Build the finalize_outputs CLI parser (separate from main so it can be tested)."""
    parser = HyphenUnderscoreParser(description='Process merged logits to produce final outputs.')
    parser.add_argument('input_path', type=str,
                      help='Path to the merged logits Zarr store')
    parser.add_argument('output_path', type=str,
                      help='Path for the finalized output Zarr store')
    parser.add_argument('--mode', type=str, choices=['binary', 'multiclass'], default='binary',
                      help='Processing mode. "binary" for 2-class segmentation, "multiclass" for >2 classes. Default: binary')
    add_threshold_arguments(parser)
    parser.add_argument('--delete_intermediates', action='store_true',
                      help='Delete intermediate logits after processing')
    parser.add_argument('--chunk_size', type=str, default=None,
                      help='Spatial chunk size (Z,Y,X) for output Zarr. Comma-separated. If not specified, input chunks will be used.')
    parser.add_argument('--num_workers', type=int, default=None,
                      help='Number of worker processes for parallel processing. Default: CPU_COUNT // 2')
    parser.add_argument('--quiet', dest='quiet', action='store_true',
                      help='Suppress verbose output')
    parser.add_argument('--num_parts', type=int, default=1,
                      help='Number of parts to split the finalization process into. Default: 1')
    parser.add_argument('--part_id', type=int, default=0,
                      help='Part ID for this process (0-indexed). Default: 0')
    return parser


def main():
    """Entry point for the vesuvius.finalize command."""
    parser = build_parser()
    args = parser.parse_args()

    # Validate partitioning arguments
    if args.part_id < 0 or args.part_id >= args.num_parts:
        parser.error(f"Invalid part_id {args.part_id} for num_parts {args.num_parts}. part_id must be 0 <= part_id < num_parts")

    effective_threshold = resolve_threshold(parser, args)

    chunks = None
    if args.chunk_size:
        try:
            chunks = tuple(map(int, args.chunk_size.split(',')))
            if len(chunks) != 3: raise ValueError()
        except ValueError:
            parser.error("Invalid chunk_size format. Expected 3 comma-separated integers (Z,Y,X).")
    
    try:
        finalize_logits(
            input_path=args.input_path,
            output_path=args.output_path,
            mode=args.mode,
            threshold=effective_threshold,
            delete_intermediates=args.delete_intermediates,
            chunk_size=chunks,
            num_workers=args.num_workers,
            verbose=not args.quiet,
            num_parts=args.num_parts,
            part_id=args.part_id
        )
        return 0
    except Exception as e:
        print(f"\n--- Finalization Failed ---")
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == '__main__':
    import sys
    sys.exit(main())
