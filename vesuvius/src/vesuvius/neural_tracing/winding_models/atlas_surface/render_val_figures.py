"""Render one validation cube's figures from the job file `train._start_val_figures` wrote, then delete the file."""
import os
import pickle
import sys


def main(path: str) -> None:
    from vesuvius.neural_tracing.winding_models.atlas_surface.train import render_val_figures

    try:
        with open(path, "rb") as f:
            job = pickle.load(f)
    finally:
        os.unlink(path)
    render_val_figures(job)


if __name__ == "__main__":
    main(sys.argv[1])
