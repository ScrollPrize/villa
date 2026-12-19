---
id: prizes
title: "Open Prizes"
sidebar_label: "Open Prizes"
# Structured mirror of the open prizes described in the body of this page.
# Read at build time by plugins/prizes-data.js and rendered on the landing
# page (usePluginData("prizes-data")). KEEP IN SYNC with the body copy:
# editing amounts/tiers here updates the landing automatically.
prizes:
  - id: grand-prize-2027
    title: "2027 Grand Prize"
    amount: 1000000
    cadence: "Deadline June 25th, 2027"
    href: "/prizes#2027-grand-prize"
    hook: "Fully unroll and make readable one of 13 sealed scrolls."
    featured: true
    tiers:
      - name: "1st"
        amount: 800000
      - name: "2nd"
        amount: 100000
      - name: "3rd"
        amount: 50000
      - name: "4th"
        amount: 50000
  - id: 3d-ink-detection
    title: "3D Ink Detection"
    amount: 150000
    cadence: "Deadline January 10th, 2027"
    href: "/prizes#3d-ink-detection-prize"
    hook: "Detect ink directly in the 3D CT volume, without a segmentation."
  - id: first-letters-2027
    title: "First Letters"
    amount: 250000
    cadence: "Max 5 more scrolls · Deadline June 25th, 2027"
    href: "/prizes#first-letters-prizes"
    hook: "$50,000 per scroll across the eligible unread scroll volumes: uncover 10 letters within a single 4 cm² area."
  - id: first-title
    title: "PHerc. Paris. 4's Title"
    amount: 50000
    cadence: "Deadline June 25th, 2027"
    href: "/prizes#first-title-prize"
    hook: "Discover the title of PHerc. Paris. 4 (Scroll 1) — any scan, including the 2.4 µm volumes."
  - id: progress-prizes
    title: "Progress Prizes"
    amount: 590000
    unit: "per year"
    cadence: "Awarded monthly"
    href: "/prizes#progress-prizes"
    hook: "Open-ended awards for open source contributions — including $20,000 every month for the best submission."
    tiers:
      - name: "Best of the month"
        amount: 20000
      - name: "Gold Aureus"
        amount: 20000
      - name: "Denarius"
        amount: 10000
      - name: "Sestertius"
        amount: 2500
      - name: "Papyrus"
        amount: 1000
---

<head>
  <html data-theme="dark" />

  <meta
    name="description"
    content="Open Vesuvius Challenge prizes: win cash for finding the first letters or title in a Herculaneum scroll, plus monthly progress prizes for open source work."
  />

  <meta property="og:type" content="website" />
  <meta property="og:url" content="https://scrollprize.org" />
  <meta property="og:title" content="Vesuvius Challenge" />
  <meta
    property="og:description"
    content="Open Vesuvius Challenge prizes: win cash for finding the first letters or title in a Herculaneum scroll, plus monthly progress prizes for open source work."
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
    content="Open Vesuvius Challenge prizes: win cash for finding the first letters or title in a Herculaneum scroll, plus monthly progress prizes for open source work."
  />
  <meta
    property="twitter:image"
    content="https://scrollprize.org/img/social/opengraph.jpg"
  />
</head>

import PrizePoolBanner from '@site/src/components/PrizePoolBanner';
import EligibleVolumes from '@site/src/components/atlas/EligibleVolumes';

Vesuvius Challenge is ongoing and **YOU** can win the below prizes and help us make history!

<PrizePoolBanner />

## 2027 Grand Prize {#2027-grand-prize}

<div className="vc-prize-meta">
<div className="vc-deadline">Deadline: June 25th, 2027 (11:59pm Pacific)</div>
<div className="vc-submit">

[Submission Form](https://forms.gle/wvNK7DkNKuRKjHJdA)

</div>
</div>

**<span className="vc-money">\$800,000</span> to the first team or individual to fully unroll and make readable a scroll from the set below.** We also have prizes for **second place (<span className="vc-money">\$100,000</span>)**, **third place (<span className="vc-money">\$50,000</span>)**, and **fourth place (<span className="vc-money">\$50,000</span>)** — <span className="vc-money">\$1,000,000</span> in total. Prizes are awarded according to the rules listed below.

Prizes will be awarded to any team or individual that fully digitally unrolls and makes readable (according to the conditions and requirements specified below) one of the eligible CT scans of carbonized scrolls from Herculaneum:

<EligibleVolumes prize="grand-prize-2027" />

<details>
<summary>Submission criteria and requirements</summary>

**General conditions**

* Pipeline fully reproducible and code shared under an open source license (e.g. MIT), published publicly on GitHub. It does not have to be open source at the time of submission, but you have to make it open source under a permissive license, publicly on GitHub, to accept the prize.
* Pipeline should be seamlessly integrated in the [VC3D](https://github.com/ScrollPrize/villa/tree/main/volume-cartographer) software.
* 100% of the papyrus recto surface unrolled. If the scroll possesses flakes or detached patches, they should also be segmented and unrolled either in a single or in a sequence of separate tifxyz meshes. It is permissible to skip disconnected outer patches if, in aggregate, they constitute less than 10% of the total scroll surface.
* Ink detection or renders with ink should be produced from or on top of the flattened images. Columns of text should be visible everywhere. Verify that at least 70% of each counted column's preserved characters are legible. Legible characters only count as legible when identified on a letter-by-letter basis without papyrological interpolation. If text is not displayed, that area will be counted as "non legible" unless an explanation for the lack of ink is provided — an explanation is valid only if the Vesuvius Challenge Team acknowledges it as valid.
* No overlap between training and prediction regions, for every learned stage of the pipeline: ink detection, surface prediction, fiber prediction or anything else. Overlap leads to the memorization of annotated labels, so no model's outputs may overlap with any data used to train it.
* In case multiple eligible submissions are concurrently evaluated, a ranking will be determined counting the number of legible lines in the submitted images, abiding by the legibility criteria defined before.
* You may use any information or resource that is publicly available (published scholarship, other scrolls' data, segments, or models, third-party pretrained models, etc.), provided that use is permitted by that resource's own license or terms. Higher resolution scans of the submitted scroll volume, and data derived from them, cannot be used.

**Compute and data conditions**

* Unlimited time, compute, and manual effort may be spent creating generic ML datasets to train ML models.
* Any dataset created or used to train ML models must be published publicly, under a CC-BY-NC 4.0 license.
* If pseudo-labeling (or iterative labeling) is used to improve and train ink detection models, the datasets and checkpoints at every stage must be released under a CC-BY-NC 4.0 license.
* If any part of training or inference is stochastic, random seeds must be fixed and reported, for both training and inference.
* For any trained model, the full experiment-tracking run (e.g. Weights & Biases) must be shared publicly, for both training and inference.
* The unrolling pipeline should be fully automated; up to 8 documented hours of human annotation / input are tolerated.

**Submitting your result**

A submission must include the following:

* **Meshes.** The submission must contain a set of meshes in tifxyz format whose union corresponds to the totality of the scroll surface to be virtually unwrapped. Each tifxyz must already include a low-distortion isometric 2D parametrization (flattening). At most one mesh per full column of text (plus its margins) will be accepted; smaller meshes are not considered valid unless they localize regions where the papyrus is broken, or detached patches. Name each mesh with a sequential column number (e.g. `column_01.tifxyz`, `column_02.tifxyz`, ...) following the order of the windings, so every mesh is identifiable by its column.
* **Images.** Submissions must include images of the virtually unwrapped papyrus, showing visible and legible text.
  * Submit a single static image for each column or sequence of consecutive wraps. Images must be generated programmatically from the reconstructed CT scan volume and the corresponding mesh submitted in the same package, and should not contain manual annotations of characters or text.
  * Specify which scroll each image came from.
  * Name each image after the tifxyz mesh (from the same package) used to generate it — carrying the same sequential column number — so every image is traceable to the exact surface it was rendered from.
  * Include scale bars showing the size of 1cm on each submission image.
  * Also include a single banner image spanning the full unrolled scroll, showing ink detection results across all columns, with each column's number overlaid on it — so the whole submission can be checked against the numbered meshes and images at a glance.
* **Methodology.** A detailed technical description of how your solution works. We need to be able to reproduce your work, so please make this as easy as possible:
  * Please create a Docker image that we can easily run to reproduce your work, and please include system requirements.
  * Please include an easily accessible link from which we can download it.
* **False-positive mitigation.** If there is any risk of your model producing spurious patterns — apparent letterforms that are not actually supported by the data — please let us know how you mitigated that risk. Tell us why you are confident that the results you are getting are real.
  * The larger your model's window size, the easier it is for it to invent plausible letterforms instead of recovering real ink. Large windows are fine, but you must demonstrate that the text is not hallucinated — for example by finding plausible text on held-out regions.
* **Held-out validation.** Run your method on the public input renders/volumes with known ground truth (using k-fold validation if you trained on them) and include the results. We may also run your method, following your instructions, on held-out data with known ground truth.
* **Other information.** Feel free to include any other things we should know.

If you're competing as a team, please have your team leader submit your results. We will communicate with the team leader exclusively, and any prize money will be distributed according to the instructions of the team leader. You'd have to sort out within your team how to split any prizes.

**Review process**

All submissions will be assessed by the Review Team, which consists of a Technical Team to review your methodology, and an independent Papyrology Team to review your results.

**1. Technical assessment.** The Technical Team will look at your method, and try to reproduce your results independently. We may also try to apply your techniques to other scrolls to see if they are able to generate new results there.

* We will work with you on reproducing your solution. We might have questions, such as how your code works, how to use your manual tools (if applicable), and so on. Please make it as easy for us to run your code as reasonably possible, but also don't wait until your solution is perfect. If you have any questions, or if you're wondering if you're ready to submit, just reach out!
* We will acknowledge having received your submission within a week. Depending on the difficulty of verifying your methodology, it might take longer until we are able to make our final assessment.
* In case there are multiple teams that submit qualifying results, the team that submitted first will win (independent of how long our assessment takes).

**2. Papyrological assessment.** Once we are reasonably confident that your solution is technically valid and appears to meet the qualifications, we will share your results with the Papyrology Team, who will judge if the text is legitimate and meets the required legibility standards. Each submitted column is distributed to one or more papyrologists, who independently attribute a legibility score to it; a column counts toward the legibility thresholds above only once it is scored as legible.

**Additional terms**

* Do not make your discovery public until winning the prize is officially announced. We will work with you to announce your findings.
* If no team meets the criteria by the deadline, we reserve the right to award the prizes to the teams that came closest. This is not a guarantee — we will only award prizes if we believe the spirit of the prize has substantially been met and if a submission comes very close to the objective threshold. This is entirely at our discretion.
* We will work with the winners to verify their results, put them in a historical context, and co-publish them in academic venues where applicable.
* The general [Terms and Conditions](#terms-and-conditions) at the bottom of this page also apply.

</details>

<details>
<summary>How to get started</summary>

This is a big prize, and it breaks into two stages: first **segmentation** (unrolling the whole scroll into a flat surface), then **ink detection** on that surface. The two stages need quite different skills, so this is a great prize to tackle as a team — one person who enjoys unwrapping, one who enjoys ink detection.

**Stage 1 — segment the whole scroll.** We'd tackle large-scale whole-scroll segmentation first. Our current state of the art for this is the **spiral fitter**, but you don't have to use it — we'd love for someone to build something better.

* If you do use the spiral fitter, follow the [spiral fitting tutorial](/tutorial_spiral) to get started.
* The spiral needs evidence and constraints to fit to: annotations of points that lie on the same winding versus different windings, fibers, the umbilicus, and so on. See [winding constraints](/open_problems/winding_annotations) for how these annotations work and how to create them.
* Run the fit, then **inspect the result in VC3D** ([VC3D tutorial](/tutorial_VC3D)) to see how good the unrolling is, and iterate on the constraints. In particular, check if you can visually follow horizontal papyrus fibers across the page -- this is an indication the segmentation is good (and not jumping between sheets).

**Stage 2 — detect ink.** Once you can unroll large areas, render them and try detecting ink on them. This is the same problem as the [First Letters prize](#first-letters-prizes) below — start there — except now you need it to work well across most of the scroll rather than a single 4 cm² patch.

</details>

## 3D Ink Detection Prize {#3d-ink-detection-prize}

<div className="vc-prize-meta">
<div className="vc-deadline">Deadline: January 10th, 2027 (11:59pm Pacific)</div>
<div className="vc-submit">

[Submission Form](https://docs.google.com/forms/d/e/1FAIpQLSfrtktdthBIsrDoNmh5yY64Fu0MLX1EgkDoOph2WaaYP9v2hA/viewform)

</div>
</div>

**<span className="vc-money">\$150,000</span> for the best model that detects ink directly in the 3D CT volume, without relying on a segmentation.**

Ink detection is often run on 2D renders of segmented surfaces, but detecting ink directly in the 3D volume has real advantages. It only has to run once per scroll, not again for every new segment. It sidesteps the many choices that go into making a render. And a 3D ink prediction can in turn help guide segmentation. Your model is given a small cube of the scan, up to 2.5 mm across, and predicts where the ink is inside it, using only the voxels in that cube. We're looking for a method that works across many scrolls, not one tuned to each, and we'll reward readable lines, sentences and columns over scattered letters.

We evaluate submissions on the highest-z third of each 8–9 µm scroll volume listed under the [2027 Grand Prize](#2027-grand-prize) (the highest 1/3 of that listed volume's z-voxel range), so these regions may not be used for training in any form. The method that recovers the most readable text there wins.

<details>
<summary>Submission criteria and requirements</summary>

**Model requirements**

* During inference, your method must take a single 3D crop of the volume as input, at most 2.5 mm on each side (so 256×256×256 voxels at 9 µm is fine), and output an ink prediction for that crop. Note that the 2.5 mm limit applies only during inference: you may train on larger patches.
* Inference must not depend on a segmentation, mesh or any information from outside the crop, with the two exceptions below.
* You may predict intermediate quantities (e.g. surfaces or fibers) from the same crop.
* Similarly, any post-processing may only use information from within the current crop.
* Exception 1: an umbilicus file, giving the centre of the scroll on each z-slice, may be used as an extra input to your method.
* Exception 2: simple blending of overlapping predictions from adjacent crops during inference (e.g. averaging or weighted tiling) is allowed.
* Your method, including any model weights and settings, must be applied unchanged to every evaluation scroll. Per-scroll fine-tuning or per-scroll parameter choices are not allowed.

**Judging**

The reserved evaluation regions are the highest-z third of each 8–9 µm scroll volume listed under the [2027 Grand Prize](#2027-grand-prize) (the highest 1/3 of that listed volume's z-voxel range), plus any other scan, at any resolution, covering the same physical region. No data from them may be used for training in any form: supervised training or fine-tuning, self-supervised pretraining, distillation, pseudo-labels or manual labels. Nor may you use any model trained on them, whether as a teacher, an initialisation or a component. The following are specific exceptions, which you may use in any of these ways. They were trained or produced partly using reserved data, but without information about ink:

* the [DINOVOL](https://github.com/ScrollPrize/villa/tree/main/dinovol) checkpoints released by the Vesuvius Challenge team on [Hugging Face](https://huggingface.co/scrollprize);
* the [ATLAS-15k dataset](https://huggingface.co/datasets/Qualzz20/ATLAS-15k) (revision `fabd0c5`), restricted to its patches outside the reserved regions. It contains surface geometry only.

You may run your model on the reserved regions during development, e.g. to inspect predictions or choose hyperparameters, but your final model must be trained only on other data, reproducibly from what you submit. All other data, at any resolution, is yours to use however you like. We may also evaluate on additional unreleased data.

As a consequence of these rules, popular team and community models are allowed, alongside DINOVOL: for example [reader-v3](https://github.com/DomRusso2/reader-v3), [reader-v4](https://github.com/DomRusso2/reader-v4), [ink_9um](https://huggingface.co/scrollprize/ink_9um) and the [m7 surface prediction model](https://huggingface.co/scrollprize/surface_m7_nnunet). Weights pretrained on non-scroll data by third parties are allowed too, for example ImageNet-pretrained backbones. A non-commercial license on a model or its training data (e.g. CC BY-NC) does not by itself make a submission ineligible, but you are responsible for making sure your use complies with each resource's license.

We expect a winning method to detect legible text in at least 5 of the reserved scroll regions, in each revealing at least ten consecutive letters on a single line or across two consecutive lines. If no submission reaches this bar, we may still award all or part of the prize to the strongest submissions, at our discretion.

Among submissions that meet this bar, the prize goes to the method that recovers the most total readable text on our evaluation data, as judged by our papyrology experts. Complete words, sentences and columns carry more weight than isolated characters.

We evaluate predictions within a thin slab around the recto, and strongly favour ink that is well localised to a single sheet, without bleeding onto neighbouring sheets.

**Submission**

* Submit via the [submission form](https://docs.google.com/forms/d/e/1FAIpQLSfrtktdthBIsrDoNmh5yY64Fu0MLX1EgkDoOph2WaaYP9v2hA/viewform) before the deadline.
* Include: code, model weights, a script that runs inference on a whole volume or on a z-range of one (z-ROI), instructions for running it, and a short write-up of your method. List every volume and region used in training, with coordinates, so we can verify none overlaps a reserved region.
* You don't need to find or point us to the letters yourself: we run your inference script on the evaluation data and look for text there. You don't need to submit segments or regions of interest to evaluate on (but do list your training data, as above).
* You may state a preferred slab thickness around the recto for rendering your predictions. We'll use it, but may also try others.
* Your submission does not need to be open source when you submit it, but to be eligible, your code, model weights and training data must be publicly released under an open license by the deadline. Non-commercial licenses such as CC BY-NC 4.0 are fine.
* The general [Terms and Conditions](#terms-and-conditions) at the bottom of this page also apply.

</details>

## First Letters Prizes {#first-letters-prizes}

<div className="vc-prize-meta">
<div className="vc-deadline">Deadline: June 25th, 2027 (11:59pm Pacific)</div>
<div className="vc-submit">

[Submission Form](https://forms.gle/TM5ao8GwC2mDrdLk9)

</div>
</div>

One of the frontiers of Vesuvius Challenge is finding techniques that work across multiple scrolls.
While we’ve discovered text in some of our scrolls, others have not yet produced legible findings.
For these prizes, your mission is to prove that ink detection works on scrolls where nothing has been read yet. The review bar is deliberately high — we’d rather be slow than wrong.

**First Letters: <span className="vc-money">\$50,000</span> per scroll, for any of the eligible scroll volumes listed below.** <span className="vc-money">\$50,000</span> to the first team that uncovers 10 letters within a single 4 cm² area of that scroll — and open sources their code, data, model weights and results (after winning the prize). First Letters prizes will be awarded for a maximum of 4 more scrolls — up to <span className="vc-money">\$200,000</span> in total.

Note the eligible set here is different than the [2027 Grand Prize](#2027-grand-prize) set: it includes several other scrolls where no text has been read yet, and excludes those where letters have now been found.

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

## PHerc. Paris. 4’s Title Prize {#first-title-prize}

<div className="vc-prize-meta">
<div className="vc-deadline">Deadline: June 25th, 2027 (11:59pm Pacific)</div>
<div className="vc-submit">

[Submission Form](https://forms.gle/4zeVPPBtNdSCAQa88)

</div>
</div>

Discovering a scroll’s title tells scholars what — and whom — they have been reading, and helps contextualize the entire work. We have already recovered the titles of [PHerc. 172](/data_browser/PHerc0172) and [PHerc. 139](/data_browser/PHerc0139) — but the title of Scroll 1, the scroll where the first passages were read, is still missing.

**PHerc. Paris. 4’s Title: <span className="vc-money">\$50,000</span> to the first team to discover the title of [PHerc. Paris. 4](/data_browser/PHercParis4) (Scroll 1), using any of its scans — including the 2.4 µm volumes.** Scroll 1 is one of our most-read scrolls: substantial continuous Greek text of an Epicurean prose work has been recovered, yet its author and title remain unknown. The expected title region has shown no detectable ink so far — possibly a different ink, and the top rows are physically missing — so finding it may take better methods, higher resolution, or looking somewhere new.

<div className="mb-4">
  <img src="/img/data/title_example.webp" className="w-[50%]"/>
  <figcaption className="mt-[-6px]">Visible Title in a Physically Opened Papyrus (PHerc. 1050).</figcaption>
</div>

<details>
<summary>Submission criteria and requirements</summary>

* **Mesh.** The submission must contain the mesh, in tifxyz format, of the surface region containing the title, already including a low-distortion isometric 2D parametrization (flattening).
* **Image.** Submissions must be an image of the virtually unwrapped region, showing the title visibly and legibly.
  * Illustrate the ink predictions in the spatial context of the title search, similar to what is [shown here](https://scrollprize.substack.com/p/30k-first-title-prize). You **do not** have to read the title yourself — you have to produce an image of it that our team of papyrologists is able to read.
  * Images must be generated programmatically from the reconstructed CT scan volume and the mesh submitted in the same package, and should not contain manual annotations of characters or text. Ink model outputs of this region should not overlap with any training data used.
  * Specify which scan the image comes from — any of Scroll 1’s published volumes qualifies, including the 2.4 µm ones.
  * Include a scale bar showing the size of 1 cm on the submission image, and the pixel and millimeter dimensions of a few representative letters.
  * Name the image after the tifxyz mesh (from the same package) used to generate it, so it is traceable to the exact surface it was rendered from.
* **Methodology.** A detailed technical description of how your solution works. We need to be able to reproduce your work, so please make this as easy as possible:
  * For fully automated software, consider a Docker image that we can easily run to reproduce your work, and please include system requirements.
  * For software with a human in the loop, please provide written instructions and a video explaining how to use your tool. We’ll work with you to learn how to use it, but we’d like to have a strong starting point.
  * Please include an easily accessible link from which we can download it.
* **False-positive mitigation.** If there is any risk of your model producing spurious patterns — apparent letterforms that are not actually supported by the data — please let us know how you mitigated that risk. Tell us why you are confident that the results you are getting are real.
  * The larger your model's window size, the easier it is for it to invent plausible letterforms instead of recovering real ink. Large windows are fine, but you must demonstrate the letters and words are not hallucinated — for example by validating on a held-out region with known ground-truth.
  * Do not include overlap between training and prediction regions — this leads to the memorization of annotated labels.
* **Held-out validation.** Run your method on the public input renders/volumes with known ground truth (using k-fold validation if you trained on them) and include the results. We may also run your method, following your instructions, on held-out data with known ground truth.
* **Other information.** Feel free to include any other things we should know.

* Your submission will be reviewed by the review teams to verify technical validity and papyrological plausibility and legibility.
* Submissions remain open until the prize is won: if we discover months from now that your method was right all along, you will then win.
* As with the Grand Prize, you **must not** make your discovery public until the prize is officially announced. We will work with you to announce your findings.
</details>

:::tip
The prizes above feel too ambitious? There are plenty of other ways to contribute!
:::

## Progress Prizes

<div className="vc-prize-meta">
<div className="vc-deadline">

{/* progress-prizes:deadline:start */}
Submissions are evaluated monthly, and multiple submissions/awards per month are permitted. The next deadline is 11:59pm Pacific, December 31st, 2026!
{/* progress-prizes:deadline:end */}

</div>
<div className="vc-submit">

{/* progress-prizes:form:start */}
[Submission Form](https://docs.google.com/forms/d/e/1FAIpQLSf79zOCx905RYLP0LnlKZpOrlQfCu1oI7hApFwiQAPDJSwiew/viewform)
{/* progress-prizes:form:end */}

</div>
</div>

In addition to milestone-based prizes, we offer monthly prizes for open source contributions that help read the scrolls.
These prizes are more open-ended, and we have a wishlist to provide some ideas.
If you are new to the project, this is a great place to start.

**Best Submission of the Month: <span className="vc-money">\$20,000</span>, guaranteed every month, to the single best submission — selected by the Vesuvius Challenge team.**

Beyond that, progress prizes will be awarded at a range of levels based on the significance of the contribution, typically <span className="vc-money">\$20,000</span>, <span className="vc-money">\$10,000</span>, <span className="vc-money">\$5,000</span>, <span className="vc-money">\$2,500</span>, <span className="vc-money">\$1,000</span>, <span className="vc-money">\$500</span> or <span className="vc-money">\$250</span>.

We favor submissions that:
* Are **released or open-sourced early**. Tools released earlier have a higher chance of being used for reading the scrolls than those released the last day of the month. This includes releasing model weights and training data where applicable.
* Actually **get used**. We’ll look for signals from the community: questions, comments, bug reports, feature requests. Our Annotation Team will publicly provide comments on tools they use.
* Improve results quantitatively on **real data**. If you are working on [ink detection](/data_datasets#ink-labels-2026-07) or [surface prediction](/data_datasets#surface-labels-2026-07) your method should be evaluated on our public datasets. If you are generating inputs for the [spiral fit](/tutorial_spiral#what-goes-in), compare against our existing ones: our [fiber traces](https://github.com/ScrollPrize/villa/tree/main/vesuvius/src/vesuvius/neural_tracing/tracers/fibers) and [winding inference model](https://huggingface.co/scrollprize/winding_surface_model).
* **Show side-by-side comparisons with existing methods** on real data, as images (for example in your submission's README). Your submission needs to *sell* your method: convince us that it works better than what already exists, on diverse real data, not just on one cherry-picked region. For ink detection, show before/after examples on several different scrolls. For virtual unwrapping, show your output surface (covering a significant area, with papyrus fibers visible) and the same region in XY cross-section, showing that it doesn't jump across sheets — alongside surfaces generated by alternative methods for the same region.
* Resolve outstanding **bugs in tools that people are using**, and that you are using yourself, evidenced by before/after screenshots, logs, etc. Fixes for issues that are theoretically wrong but rarely or never cause problems in practice are unlikely to be awarded.
* Are **well documented**. It helps a lot if relevant documentation, walkthroughs, images, tutorials or similar are included with the work so that others can use it!

Any contribution that makes any of the [Open Problems](/2026_open_problems) easier to address will be eligible for a Progress Prize.
We maintain a [public wishlist](https://github.com/ScrollPrize/villa/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22help%20wanted%22) of ideas that would make excellent progress prize submissions.
[Improvements to VC3D](https://github.com/ScrollPrize/villa/issues?q=is%3Aissue%20state%3Aopen%20label%3AVC3D) can be also considered for progress prizes!
Some are additionally labeled as [good first issues](https://github.com/ScrollPrize/villa/issues?q=is%3Aissue%20state%3Aopen%20label%3A%22good%20first%20issue%22) for newcomers!
We discourage standalone analytic, auditing or evaluation tools, and instead encourage work that directly **advances unwrapping or ink detection**.

If you make multiple small contributions in a month, for example improvements to tooling, please bundle them into a single submission. More substantial contributions (new methods, models or datasets) should each be submitted separately, unless they are closely coupled.

<details>
<summary>Submission criteria and requirements</summary>

**Core Requirements:**
1. Problem Identification and Solution
   * Address a specific challenge using Vesuvius Challenge scroll data
   * Provide clear implementation path and a demonstration of its use
   * Demonstrate significant advantages over existing solutions
2. Documentation
   * Include comprehensive documentation
   * Provide usage examples
3. Technical Integration
   * Accept standard community formats (e.g. OME-Zarr or Zarr arrays, tifxyz quadmeshes, triangular meshes)
   * Maintain consistent output formats
   * Designed for modular integration
</details>

## Terms and Conditions

Prizes are awarded at the sole discretion of Scroll Prize, Inc. and are subject to review by our Technical Team, Annotation Team, and Papyrological Team. We may issue more or fewer awards based on the spirit of the prize and the received submissions. You agree to make your method open source if you win a prize. It does not have to be open source at the time of submission, but you have to make it open source under a permissive license to accept the prize. This does not apply to the [3D Ink Detection Prize](#3d-ink-detection-prize), which has its own rule: code, weights and training data must be openly released by its deadline, and non-commercial licenses are fine. Submissions for milestone prizes will close once the winner is announced and their methods are open sourced. Scroll Prize, Inc. reserves the right to modify prize terms at any time in order to more accurately reflect the spirit of the prize as designed. Prize winner must provide payment information to Scroll Prize, Inc. within 30 days of prize announcement to receive prize.
