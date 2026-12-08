# 🏛️ villa

[![MIT licensed][licence-badge]][licence-url]
[![Stars][stars-badge]][stars-url]
[![Discord chat][discord-badge]][discord-url]

Vesuvius Challenge is an open science research organization reading the carbonized Herculaneum scrolls without unrolling them.  
This repository contains the source code for Vesuvius Challenge: scroll tools, libraries, our website, and data processing scripts.

---

## Libraries for Accessing Scrolls

### [vc_reader](vc_reader/)
Tools for working with Vesuvius Challenge data: discover scans and annotations, read and sample large CT volumes, and transform image and label inputs on CPU or CUDA for PyTorch training pipelines.

### [vesuvius](vesuvius/)
A Python library for accessing CT scans of ancient scrolls, and for training and running the ML models used throughout the pipeline (e.g. surface prediction).

### [vc_object_store](vc_object_store/)
A SQLite object database (`.vcobj`) for scroll geometry: surfaces, fibers, point collections, tracks and umbilici, with revision history and links between objects. Used by VC3D and spiral fitting.

---

## Machine Learning, Dataset & Rendering Tools

### [foundation](foundation/)
Tools to build/manage scroll datasets and cloud infrastructure, including photogrammetry masking.

### [ink-detection](ink-detection/)
Training and inference tools for Vesuvius Challenge ink detection models, built on the model that won the 2023 Grand Prize.  
Originally developed by [Youssef Nader](https://github.com/younader) and [Luke Farritor](https://github.com/lukeboi), extended by the Vesuvius Challenge team.

### [dinovol](dinovol/)
A self-supervised 3D DINO implementation for learning volumetric representations from scroll CT scans.

---

## Unwrapping (Segmentation) Pipelines

### [VC3D (surface tracer)](volume-cartographer)
A semi-automatic segmentation pipeline to extract papyrus sheets from CT scans of ancient scrolls.
As of September 2025, it is the approach used by the Vesuvius Challenge team.
Developed by [Hendrik Schilling](https://github.com/hendrikschilling) and [Sean Johnson](https://github.com/bruniss) as a fork of [Volume Cartographer](https://github.com/educelab/volume-cartographer).

### [lasagna](lasagna/)
A PyTorch-based optimization framework for growing and refining papyrus surface meshes, offered as an alternative to VC3D's GrowPatch. It can jointly optimize several stacked sheets so they stay consistent with each other, and also drives fiber tracing.

### [spiral fitting](spiral-fitting)
A fully automatic unwrapping pipeline that fits a single, globally coherent spiral to an entire scroll by deforming an ideal spiral to match traced patches, fiber skeletons, and winding annotations.
Originally developed by [Paul Henderson](https://github.com/pmh47).

---

## Supporting Resources

### [scrollprize.org](scrollprize.org/)
Source for the [Vesuvius Challenge website](https://scrollprize.org).

### [Hugging Face](https://huggingface.co/scrollprize)
Released model checkpoints.

### [Weights & Biases](https://wandb.ai/vesuvius-challenge/projects)
Training run logs.

### [gpu_manager](gpu_manager/)
A cooperative manager for sharing CPU, GPU and VRAM budgets between jobs on one machine.

---

## Citing

If you use any software from this repository in academic work, please cite:

```bibtex
@misc{angelotti2026complete,
  title         = {Complete virtual unwrapping and reading of a rolled Herculaneum papyrus},
  author        = {Angelotti, Giorgio and Parsons, Stephen and Nicolardi, Federica and Nader, Youssef and Johnson, Sean and Josey, David and Henderson, Paul and Schilling, Hendrik and Rudolph, Johannes and McDonald, Forrest and Rafael Dal Pr{\'a}, Elian and Tafforeau, Paul and Mirone, Alessandro and Parker, C. Seth and Posma, Jan Paul and Kyles, Benjamin and Vergara, Claudio and Lavorante, Alessia and Villa, Rossella and Robustelli, Maria Chiara and D'Angelo, Marzia and Del Mastro, Gianluca and McOsker, Michael and Fleischer, Kilian and Chapman, Christy and Friedman, Nat and Seales, W. Brent},
  year          = {2026},
  eprint        = {2606.29085},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2606.29085}
}
```

Some tools ask for additional citations:

- **[spiral fitting](spiral-fitting/)**: please also cite Henderson, *Virtually Unrolling the Herculaneum Papyri by Diffeomorphic Spiral Fitting*, WACV 2026 (BibTeX in the [spiral-fitting README](spiral-fitting/README.md#citing)).
- **[VC3D](volume-cartographer/)**: please also cite EduceLab's original Volume Cartographer ([doi:10.5281/zenodo.4604881](https://doi.org/10.5281/zenodo.4604881)), using the citation given on that Zenodo record.

Publications that use Vesuvius Challenge data must also cite the dataset; see [How to Cite](https://scrollprize.org/data#how-to-cite).

---

## Deprecated

### [thaumato-anakalyptor](deprecated/thaumato-anakalyptor/)
A semi-automatic segmentation pipeline to extract papyrus sheets from CT scans of ancient scrolls.  
Originally developed by [Julian Schilliger](https://github.com/schillij95). Superseded by [VC3D](volume-cartographer) and [lasagna](lasagna/).

### [vesuvius-c](deprecated/vesuvius-c/)
A single-header C library for accessing CT scans of ancient scrolls.

### [crackle-viewer](deprecated/crackle-viewer/)
A GUI tool to inspect and label ink on virtually unwrapped segments of ancient scrolls.  
Originally developed by [Julian Schilliger](https://github.com/schillij95).

### [discord_chatbot](deprecated/discord_chatbot/)
A Retrieval-Augmented Generation chatbot for answering questions from Discord chat history.

[licence-badge]: https://img.shields.io/github/license/ScrollPrize/villa?color=blue
[licence-url]: https://github.com/ScrollPrize/villa/blob/main/LICENSE
[stars-badge]: https://img.shields.io/github/stars/ScrollPrize/villa?style=social
[stars-url]: https://github.com/ScrollPrize/villa/stargazers
[discord-badge]: https://img.shields.io/discord/1079907749569237093.svg?logo=discord&style=flat-square
[discord-url]: https://discord.com/invite/V4fJhvtaQn
