# Implementation

## Overview

This project implements a line-first annotation workflow backed by local U-Net retraining.

The core idea is:

- save line segments as the primary annotation asset
- convert those lines into `rgb / target / ignore` triplets
- retrain a local model from those triplets
- turn model inference into sparse proposal points for the next review pass

## Core Data Model

The persisted annotation payload is centered on saved line segments and ignore points.

```ts
Point {
    x: number;
    y: number;
}

Line {
    id: string;
    start: Point;
    end: Point;
}

IgnorePoint {
    id: string;
    position: Point;
    radius?: number;
}

Annotation {
    imageId: string;
    lines: Line[];
    ignorePoints: IgnorePoint[];
}
```

Implementation assumptions:

- coordinates are stored in original image pixel space
- `lines` are the source of truth for training supervision
- `ignorePoints` control ignored regions during dataset generation

## Runtime Components

### `editor_window.py`

Owns the main desktop workflow:

- file list
- annotation state
- proposal cache invalidation
- suggestion ranking for the current image
- launch path into the U-Net export and retrain flow

### `annotation_image_view.py`

Handles drawing and input behavior for:

- saved line segments
- active chain preview
- proposal points and highlighted suggestions
- ignore points

### `annotation_metadata_service.py`

Loads and saves per-image annotation JSON files.

### `unet_sample_slicer_service.py`

Builds the training dataset from processed images:

- slices large images into overlapping crops
- renders target masks from saved lines
- renders ignore masks from ignore points and sampled background
- writes train/test triplets plus an export manifest

### `unet_training_service.py`

Owns the model lifecycle:

- triplet loading
- train/validation/test split handling
- model construction
- training loop
- inference on full images
- proposal-cache generation

## Training Data Contract

Each exported sample contains:

1. `*_rgb.png`
2. `*_target.png`
3. `*_ignore.png`

### Target mask semantics

- white: positive line evidence
- black: background

Saved line segments are rendered with fixed line width and endpoint emphasis.

### Ignore mask semantics

- `0`: supervised pixel
- `255`: ignored pixel

Positive pixels are always supervised. Background supervision is sampled to maintain a practical YES:NO ratio while manual ignore regions remain excluded.

## Proposal Cache Contract

Each image may have one proposal cache file in the annotations workspace.

The cache stores:

- model version
- sparse candidate points
- candidate scores and weights
- probability map
- pre-ranked line-pair records

The editor rebuilds a cache when:

- no cache exists
- the cache is unreadable
- the cache was built with an older model version

## Suggestion Flow

### Initial state

Before the first point is accepted, the editor ranks candidate line pairs from the cached proposal data and exposes a small set of likely endpoints.

### Continuation state

After one point is active, the editor reranks valid continuations from that start point while respecting:

- minimum line length
- no unintended middle intersections
- endpoint snapping rules

## Model Regimes

The project exposes three staged presets:

- `small`
- `medium`
- `max`

Each preset fixes:

- encoder family
- training epochs and patience
- tile size and stride
- loss configuration
- augmentation policy

The goal of the staged design is to keep the workflow useful from very small datasets up to more mature local corpora.

## File Outputs

Runtime-generated files are written under `solar-data-temp/`:

- `annotations/`
- `unet/`
- `unet-slides/`
- `logs/`

This keeps source images separate from generated supervision, model outputs, and caches.

## Current Constraints

- the workflow is designed for local Windows execution
- the project assumes ML dependencies are already installed
- image discovery currently targets `rgb_*.tif`
- proposal guidance is point-based, not polygon-based
