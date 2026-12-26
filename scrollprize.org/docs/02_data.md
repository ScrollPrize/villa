---
title: "Data Formats"
sidebar_label: "Data Formats"
---

<head>
  <html data-theme="dark" />

  <meta
    name="description"
    content="Vesuvius Challenge open data portal: synchrotron X-ray CT volumes, segments, and meshes of the carbonized Herculaneum scrolls for virtual unwrapping research."
  />

  <meta property="og:type" content="website" />
  <meta property="og:url" content="https://scrollprize.org" />
  <meta property="og:title" content="Vesuvius Challenge" />
  <meta
    property="og:description"
    content="Vesuvius Challenge open data portal: synchrotron X-ray CT volumes, segments, and meshes of the carbonized Herculaneum scrolls for virtual unwrapping research."
  />
  <meta
    property="og:image"
    content="https://scrollprize.org/img/social/opengraph.jpg"
  />

  <meta property="twitter:card" content="summary_large_image" />
  <meta property="twitter:url" content="https://scrollprize.org" />
  <meta property="twitter:title" content="Vesuvius Challenge" />
  <meta
    property="twitter:description"
    content="Vesuvius Challenge open data portal: synchrotron X-ray CT volumes, segments, and meshes of the carbonized Herculaneum scrolls for virtual unwrapping research."
  />
  <meta
    property="twitter:image"
    content="https://scrollprize.org/img/social/opengraph.jpg"
  />
</head>

import JsonLd from '@site/src/components/JsonLd';

<JsonLd data={{ "@context":"https://schema.org","@type":"Dataset","name":"Herculaneum Scrolls — X-ray CT Data Portal","description":"Open data portal aggregating synchrotron micro-CT volumes, extracted surface segments, meshes, and ML predictions of the carbonized Herculaneum scrolls and fragments.","url":"https://scrollprize.org/data","creator":{"@type":"Organization","name":"Vesuvius Challenge","url":"https://scrollprize.org/"},"measurementTechnique":"X-ray computed tomography","keywords":["Herculaneum scrolls","papyri","X-ray CT","virtual unwrapping","ink detection","machine learning"],"isAccessibleForFree":true,"license":"https://dl.ash2txt.org/LICENSE.txt","distribution":{"@type":"DataDownload","encodingFormat":"image/tiff","contentUrl":"https://scrollprize.org/data"} }} />

**Quick start:** [example quick data access notebook](https://github.com/ScrollPrize/open-data/blob/main/examples/get-to-know-a-dataset.ipynb)

## Overview

A vast library of papyrus scrolls in ancient Herculaneum was buried beneath volcanic mud and ash during the 79 AD eruption of Mount Vesuvius. The scrolls were carbonized into a fragile but remarkably preserved state. The Vesuvius Challenge uses synchrotron micro‑CT imaging to study both **intact scrolls** and **detached fragments**.

## Multiple datasets

This portal aggregates multiple released datasets under one Vesuvius Challenge data portal.

- **Vesuvius Challenge - CT Scans of Herculaneum Papyri**: newer scans released directly by Vesuvius Challenge. Most current releases on this portal belong to this dataset.
- **EduceLab-Scrolls**: the legacy dataset. Scrolls 1-4 and Fragments 1-6 scanned before 2025 at DLS belong to this dataset.

If you are publishing or presenting results, make sure you cite the dataset that corresponds to the scans you used.

## Data repositories

We host the dataset in the **open data bucket**: `s3://vesuvius-challenge-open-data/`, usable with any S3‑compatible client (e.g., AWS CLI, boto3, s3fs, etc.). It's also [browsable directly](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/index.html).

An overview of the dataset can be found in the [Data Browser](data_browser).
The browser is the unified sample index for both scrolls and fragments.
For deeper exploration, use [Curated Datasets](data_datasets) for ready-to-use bundles built for specific research tasks.

## What's included

The open data repository provides a consistent set of artifacts across scrolls and fragments:

- **Volumes**: 3D micro‑CT reconstructions of papyrus (primary input for virtually unrolling).
- **Segments**: extracted papyrus surfaces (geometry + surface‑aligned "texture" volumes).
- **Representations / Predictions**: derived products such as ML‑predicted surfaces and ink detection outputs (when available).
- **Metadata**: lightweight JSON/text files that describe scans, exports, and processing (where available).

## Formats at a glance

This is a practical "what you'll actually see on disk" summary.

| Data type                        | What it represents                                             | Common formats                                                  |
| -------------------------------- | -------------------------------------------------------------- | --------------------------------------------------------------- |
| **Volumetric scans ("volumes")** | 3D density/intensity values from CT reconstruction             | **OME‑Zarr** (primary), sometimes **TIFF stacks**               |
| **Segment surface volumes**      | 2D/3D data extracted along a papyrus surface at several depths | **OME‑Zarr** and/or **TIFF stacks** (`00.tif`, `01.tif`, …)     |
| **Surface geometry ("meshes")**  | The 3D sheet geometry and its flattened mapping                | **OBJ** meshes, plus **TIFXYZ** (x/y/z TIFF triplet + metadata) |
| **Model outputs**                | Predicted surfaces, ink probability maps, derived images       | **OME‑Zarr** (volumetric outputs), **TIFF** (image outputs)     |
| **Metadata**                     | Provenance, parameters, IDs, links between artifacts           | **JSON** (and occasional text files)                            |

### Why OME‑Zarr?

OME‑Zarr is the primary distribution format because it is cloud‑optimized (chunked, multi‑resolution) and supports **streaming / partial reads**—so you don't need to download entire terabyte‑scale volumes to get started.

### Reading the `.vcd3d.zarr` volumes

The newest volumes, for example the reconstructions of 23 December 2026, are published only as `*.vcd3d.zarr`. These are Zarr v3 stores compressed without loss with [vc-delta3d](https://github.com/ScrollPrize/vc-delta3d). VC3D opens them directly. In Python, Zarr needs that codec installed; without it, it stops with `UnknownCodecError: An implementation for codec 'vc-delta3d' is not available`. With Python 3.12 or newer:

```bash
pip install "zarr[remote]>=3.1.1" vc-delta3d aiohttp requests
```

```python
import zarr

url = (
    "https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447/volumes/"
    "20261223111419-8.139um-1.6m-99keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr"
)
volume = zarr.open_array(f"{url}/2", mode="r")  # 0 is full resolution, 2 is 4x downsampled
cube = volume[2944:3072, 1024:1152, 1024:1152]  # reads only this part, as a NumPy array
```

## Organization on disk

The repository follows this high‑level structure:

```text
{SAMPLE_ID}/
├── volumes/            # 3D reconstructed volumes (OME‑Zarr, sometimes TIFF)
├── segments/           # Extracted surfaces: meshes, surface volumes, (optional) ink results
└── representations/    # Derived artifacts (e.g., predictions)
```

You will typically browse by **sample ID** (e.g., a specific scroll or fragment), then choose the artifact you need (a volume, a segment, or a derived representation).

## Scrolls and Fragments

- Herculaneum scrolls scanned via synchrotron micro‑CT. These are the core targets for "virtual unwrapping" and reading.

- Detached fragments with exposed ink on their surfaces. These are especially useful for building and validating ML approaches (e.g., ink detection), because they provide ground truth signals.

➡️ **Browse all samples:** [Data Browser](data_browser)


## Documentation and references

- For information on the updated scans (2026), read the [technical pre-print](https://arxiv.org/abs/2606.29085).
- [Scan at ESRF Draft Info Sheet (2025)](https://docs.google.com/document/d/1CDPgx7XhNsnLJw6uErT8Z5tgY3wnETQdvXpR5Kwu9K4/edit?usp=sharing) draft regarding the 2025 scans.
- [EduceLab Data Sheet (2023)](https://drive.google.com/file/d/1I6JNrR6A9pMdANbn6uAuXbcDNwjk8qZ2/view?usp=sharing): technical description of the 2023 scans.
- [EduceLab-Scrolls (2023)](https://arxiv.org/abs/2304.02084): technical paper describing the original dataset work.

## How to Cite

If you use Vesuvius Challenge data in a publication or presentation, cite the dataset that corresponds to the scans you used.

### Vesuvius Challenge - CT Scans of Herculaneum Papyri

Use this citation for newer scans released directly by Vesuvius Challenge:

> Giorgio Angelotti, Stephen Parsons, Sean Johnson, Elian Rafael Dal Prà, Johannes Rudolph, Paul Tafforeau, Alessandro Mirone, Paul Henderson, Hendrik Schilling, Forrest McDonald, David Josey, Youssef Nader, C. Seth Parker, W. Brent Seales. *Vesuvius Challenge - CT Scans of Herculaneum Papyri*. Vesuvius Challenge.

### EduceLab-Scrolls

Scrolls 1-4 and Fragments 1-6 scanned at DLS before 2025 belong to the legacy EduceLab-Scrolls dataset.

- In any published abstract, cite `EduceLab-Scrolls` as the source of the data.
- In any published manuscripts using data from EduceLab-Scrolls, reference: Parsons, S., Parker, C. S., Chapman, C., Hayashida, M., & Seales, W. B. (2023). *EduceLab-Scrolls: Verifiable Recovery of Text from Herculaneum Papyri using X-ray CT*. ArXiv [Cs.CV]. https://doi.org/10.48550/arXiv.2304.02084.
- Include language similar to the following in the methods section: "Data used in the preparation of this article were obtained from the EduceLab-Scrolls dataset [above citation]."

## Support

- GitHub Issues: [Vesuvius Challenge repository](https://github.com/scrollprize/villa)
- Community Forum: [Discord](https://discord.gg/V4fJhvtaQn)

## Licenses

- [CC‑BY‑NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) (unless otherwise noted for specific assets)
- Scrolls 1-4 and Fragments 1-6 scanned at DLS before 2025 are from the EduceLab-Scrolls Dataset, copyrighted by EduceLab/The University of Kentucky. Permission to use the data linked herein according to the terms outlined above is granted to Vesuvius Challenge, with additional citation requirements listed in [How to Cite](#how-to-cite).
