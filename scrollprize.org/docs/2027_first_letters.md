---
id: first-letters-2027
slug: /2027_first_letters
title: 2027 First Letters Prize
sidebar_label: 2027 First Letters Prize (closed)
---

<head>
  <html data-theme="dark" />
</head>

import EligibleVolumes from '@site/src/components/atlas/EligibleVolumes';

:::warning[ARCHIVED]

**This prize is no longer open: all 10 First Letters prizes have been won.** See the [winners](/winners) page for the scrolls and who read them. The original prize rules are preserved below for reference.

:::

One of the frontiers of Vesuvius Challenge is finding techniques that work across multiple scrolls.
While we’ve discovered text in some of our scrolls, others have not yet produced legible findings.
For these prizes, your mission is to prove that ink detection works on scrolls where nothing has been read yet. The review bar is deliberately high — we’d rather be slow than wrong.

**First Letters: <span className="vc-money">\$50,000</span> per scroll, for any of the eligible scroll volumes listed below.** <span className="vc-money">\$50,000</span> to the first team that uncovers 10 letters within a single 4 cm² area of that scroll — and open sources their code, data, model weights and results (after winning the prize). First Letters prizes will be awarded for a maximum of 4 more scrolls — up to <span className="vc-money">\$200,000</span> in total.

Note the eligible set here is different than the [2027 Grand Prize](/prizes#2027-grand-prize) set: it includes several other scrolls where no text has been read yet, and excludes those where letters have now been found.

<EligibleVolumes prize="first-letters-2027" />

<details>
<summary>Submission criteria and requirements</summary>

* **Meshes.** The submission must contain the mesh(es), in tifxyz format, of the surface region containing the letters, already including a low-distortion isometric 2D parametrization (flattening).
* **Image.** Submissions must be an image of the virtually unwrapped segment, showing at least 10 visible and legible letters within a single 4 cm² area.
  * Submit a single static image showing the text region. Images must be generated programmatically from the reconstructed CT scan volume and the mesh(es) submitted in the same package, and should not contain manual annotations of characters or text. This includes annotations that were then used as training data and memorized by a machine learning ink model. Ink model outputs of this region should not overlap with any training data used.
  * Specify which scroll the image comes from. For multiple scrolls, please make multiple submissions.
  * Include a scale bar showing the size of 1 cm on the submission image, and the pixel and millimeter dimensions of a few representative letters.
  * Name each image after the tifxyz mesh (from the same package) used to generate it, so it is traceable to the exact surface it was rendered from.
  * Annotate the rows of text. Usually, letters in read samples run overwhelmingly parallel to the horizontal papyrus fibers — where possible, overlay your ink predictions on a fiber-visible rendering. Annotate rows without obscuring the visible text — e.g. by drawing a horizontal baseline through each row or a rectangle around it, rather than overwriting the letters themselves. Misaligned text or text without clear rows does not immediately disqualify a submission, but it does make it less likely that you found valid text.
* **Methodology.** A detailed technical description of how your solution works. We need to be able to reproduce your work, so please make this as easy as possible:
  * For fully automated software, consider a Docker image that we can easily run to reproduce your work, and please include system requirements.
  * For software with a human in the loop, please provide written instructions and a video explaining how to use your tool. We’ll work with you to learn how to use it, but we’d like to have a strong starting point.
  * Please include an easily accessible link from which we can download it.
* **False-positive mitigation.** If there is any risk of your model producing spurious patterns — apparent letterforms that are not actually supported by the data — please let us know how you mitigated that risk. Tell us why you are confident that the results you are getting are real.
  * The larger your model's window size, the easier it is for it to invent plausible letterforms instead of recovering real ink. Large windows are fine, but you must demonstrate that the text is not hallucinated — for example by finding different, plausible letters on a held-out region.
  * Do not include overlap between training and prediction regions — this leads to the memorization of annotated labels.
* **Held-out validation.** Run your method on the public input renders/volumes with known ground truth (using k-fold validation if you trained on them) and include the results. We may also run your method, following your instructions, on held-out data with known ground truth.
* **Other information.** Feel free to include any other things we should know.

* Your submission will be reviewed by the review teams to verify technical validity and papyrological plausibility and legibility.
* As with the Grand Prize, you **must not** make your discovery public until the prize is officially announced. We will work with you to announce your findings.
</details>

<details>
<summary>How to get started</summary>

**Start here: [From CT Scan to Ancient Text: A First Letters Prize Workflow](https://scrollprize.substack.com/p/from-ct-scan-to-ancient-text-a-first)** — our step-by-step guide to going from a scroll's CT scan to an ink prediction.

The short version is below. This is a suggested path, not a requirement — anything that produces a qualifying image counts.

1. **Pick a scroll** from the eligible volume list above.
2. **Open it in VC3D** from the built-in open data catalog, and **grow a segment** on the scroll's recto surface prediction with `Create Segment (GrowPatch)`, refining it by hand where the automatic growth goes wrong. See the [VC3D unwrapping tutorial](/tutorial_VC3D) for opening the catalog and growing patches, and the [segmentation tutorial](/segmentation) for more on growing and manually refining meshes.
3. **Render** the flattened segment and **run ink detection** on it, following the [ink detection tutorial](/tutorial5).
4. **Repeat** on other regions (and other scrolls) until you find 10 legible letters within a single 4 cm² area.

A few things worth knowing:

* **We don't yet know whether our existing ink models will work on these scrolls.** They might, or they might not — it may be necessary to train a scroll-specific model.
* **Sometimes ink is visible directly in the flattened render**, with no model at all (usually it shows up as bright areas). If that's already enough legible letters, that by itself qualifies for the prize.
* **If you can see a little ink but not enough**, that's a foothold: train a model on it — or fine-tune one of our [latest ink detection models](https://huggingface.co/scrollprize) — and then use [iterative labeling](/tutorial5#improving-the-model-iterative-labeling) to grow from a few visible strokes to complete words.

</details>
