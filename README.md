# Low-data Line Annotation Assistant

Human-in-the-loop line annotation assistant for roof and structure outline tracing.

Prototype desktop tool for low-data computer vision annotation.

It helps a user trace roof or structure outlines with line segments instead of dense masks, converts those edits into `rgb / target / ignore` training triplets, retrains a local U-Net, and brings the updated model back into the editor as ranked continuation hints.

Why it is useful: the first helpful model can appear after a small amount of manual work, which makes the next annotation pass faster without waiting for a large labeled dataset.

What the screenshots show: the editor UI, line-based tracing, red proposal points suggested by the current model, and the export + retraining flow that refreshes those suggestions.

Worth reviewing first: `editor_window.py`, `annotation_image_view.py`, `unet_sample_slicer_service.py`, `unet_training_service.py`, and `cached_proposals.py`.

## Overview

This repository is a small case study in human-in-the-loop computer vision tooling.

The project focuses on local, line-first annotation for roof-like and structure-outline tracing in large images. Instead of asking the user to paint masks from scratch, it captures sparse line edits, turns them into segmentation-style supervision, retrains locally, and reuses the model immediately inside the same review tool.

## What To Look At In 60 Seconds

- `editor_window.py`: main review workflow and proposal refresh behavior.
- `annotation_image_view.py`: drawing and overlay interaction.
- `unet_sample_slicer_service.py`: line edits to `rgb / target / ignore` triplets.
- `unet_training_service.py`: local retraining and proposal-cache generation.
- `cached_proposals.py`: cached red continuation hints used by the editor.

## Problem

Manual contour tracing is slow, repetitive, and expensive when the dataset is still small.

In early annotation rounds, teams often have too little labeled data to justify a full training pipeline, but too much manual work to stay efficient. This demo explores a middle ground: make each annotation pass produce usable training data, then use the updated model to reduce the cost of the next pass.

## Core Idea

- Save line segments and ignore points as the annotation source of truth.
- Convert saved edits into `rgb / target / ignore` training triplets.
- Retrain a local U-Net with staged presets: `small`, `medium`, `max`.
- Reopen the same images and show ranked red continuation hints from the updated model.
- Repeat until the annotation loop becomes faster and more useful.

This is a prototype and demo workflow, not a production-ready labeling platform.

## Workflow

1. Open a source image in the local PySide6 editor.
2. Trace the target structure with line segments.
3. Add ignore points in ambiguous areas.
4. Export annotations into `rgb / target / ignore` crops.
5. Retrain the local U-Net.
6. Reopen images and let the tool rebuild proposal caches.
7. Continue review with model-guided continuation points.

## Pipeline Diagram

```mermaid
flowchart TD
    A["Source image"] --> B["User draws roof / structure lines"]
    B --> C["Save annotations as JSON"]

    C --> D["Slice training samples"]
    D --> E["RGB crop"]
    D --> F["Target mask"]
    D --> G["Ignore mask"]

    E --> H["Local U-Net retraining"]
    F --> H
    G --> H

    H --> I["Run inference on source image"]
    I --> J["Build proposal cache"]
    J --> K["Show red continuation hints in editor"]

    K --> L["User accepts, rejects, or corrects hints"]
    L --> C
```

The workflow forms a small human-in-the-loop loop: user annotations generate training samples, the local model produces new continuation hints, and the next annotation pass improves the dataset.

## Demo Screenshots

Tracing sequence in the editor:

![Editor Overview](assets/readme/editor-overview.png)

Step 1. Start the contour with the first line segments.

![Tracing step 1](assets/readme/trace-step-1.png)

Step 2. Continue the shape with model-guided suggestions and manual corrections.

![Tracing step 2](assets/readme/trace-step-2.png)

Step 3. Refine the contour while the editor keeps ranking the next likely continuation points.

![Tracing step 3](assets/readme/trace-step-3.png)

Step 4. Finish the tracing pass with fewer manual search steps.

![Tracing step 4](assets/readme/trace-step-4.png)

Export and retraining flow:

The same workflow exports `rgb / target / ignore` triplets, slices them into training crops, and retrains the local U-Net.

![Training and slicing](assets/readme/training-slicing.png)

Train

![Training](assets/readme/train-1.png)

![Training](assets/readme/train-2.png)

## Repository Structure

```text
.
|-- README.md
|-- pyproject.toml
|-- requirements.txt
|-- requirements-core.txt
|-- requirements-ml.txt
|-- run_editor.py
|-- editor_window.py
|-- annotation_image_view.py
|-- annotation_metadata_service.py
|-- unet_sample_slicer_service.py
|-- unet_training_service.py
|-- cached_proposals.py
|-- project_paths.py
|-- docs/
|   |-- architecture.md
|   |-- evaluation_plan.md
|   |-- limitations.md
|   |-- pipeline.md
|   `-- portfolio_note.md
|-- examples/
|   |-- sample_annotation.json
|   |-- sample_proposal_cache_summary.json
|   `-- sample_training_summary.json
|-- IMPLEMENTATION.md
|-- USECASES_FLOW.md
`-- tests/
```

## Key Files To Review

- `editor_window.py`: main desktop workflow, image list, model-assisted review loop, and proposal-cache refresh behavior.
- `annotation_image_view.py`: drawing, input handling, overlay rendering, and interaction feedback.
- `unet_sample_slicer_service.py`: conversion from saved line annotations into `rgb / target / ignore` training crops.
- `unet_training_service.py`: training loop, dataset loading, inference, and proposal-cache generation.
- `cached_proposals.py`: cache loading, candidate storage, and visible-point preparation for the UI.

Additional references:

- `IMPLEMENTATION.md`: deeper implementation notes.
- `USECASES_FLOW.md`: step-by-step user workflow.
- `docs/architecture.md`: concise architecture summary for portfolio review.

## Expected Input Data

Source images are expected as `rgb_*.tif` files placed under `solar-data/`:

```text
solar-data/
  rgb_001.tif
  rgb_002.tif
  ...
```

Generated artifacts are written to `solar-data-temp/` during local use:

```text
solar-data-temp/
  annotations/
    *.annotation.json
    *.proposal-cache.npz
  unet/
    line_assist_unet.pt
    training_summary.json
    settings.json
  unet-slides/
    train/
    test/
    unet_export_manifest.json
  status/
  logs/
```

Runtime artifacts are ignored by git through `.gitignore` to keep the repository focused on code and documentation.

## How To Run Locally

1. Create and activate a Python 3.11 virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Place local `rgb_*.tif` source images in `solar-data/`.
4. Start the editor with `python run_editor.py`.

Notes:

- `PySide6`, `numpy`, and `Pillow` are required for the local editor workflow.
- `torch`, `segmentation-models-pytorch`, and `albumentations` are only needed for export + retraining.
- For GPU training, install the PyTorch build that matches your CUDA setup.

## Current Limitations

- Optimized for a local Windows workflow.
- Image discovery currently targets `rgb_*.tif` files.
- The workflow is line-first and point-guided, not a full polygon annotation suite.
- Training dependencies are heavier than the editor-only workflow.
- This repository is a prototype case study, not a finished product.

## What This Demonstrates

- Desktop tooling for human-in-the-loop annotation.
- Converting sparse annotation edits into trainable CV supervision.
- Integrating retraining into the same operator workflow instead of separating labeling and model iteration.
- Cache-based proposal generation for interactive review.
- Practical scoping of a local computer vision experiment into a small public case study.

## What I Would Improve Next

- Add a small reproducible sample dataset with fully synthetic images.
- Add lightweight benchmark scripts for proposal acceptance and annotation-time reduction.
- Add more test coverage around cache invalidation and export manifests.
- Package the editor startup flow a bit more cleanly for first-time local runs.

## Public Demo Boundaries

This repository uses sanitized screenshots, no private data, no production code, and simplified local scripts.

It is a standalone public demo focused on the workflow concept rather than a full deployment-ready annotation product.

## NDA-safe Note

This is a standalone public demo with sanitized screenshots and self-contained code.

It does not include private data, proprietary implementation details, or production system code.


