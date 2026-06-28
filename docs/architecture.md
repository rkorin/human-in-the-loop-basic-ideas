# Architecture

## Editor Layer

The desktop UI is built around `editor_window.py` and `annotation_image_view.py`.

`editor_window.py` coordinates image navigation, annotation state, proposal refresh, and the launch path into export + retraining. `annotation_image_view.py` handles drawing, overlays, and low-level user interaction for line segments, ignore points, and proposal hints.

## Annotation Persistence

Per-image annotation state is stored as JSON through `annotation_metadata_service.py`.

The saved payload keeps line segments and ignore points in original image coordinates. Those records are the source of truth for later dataset generation.

## Triplet Export

`unet_sample_slicer_service.py` converts saved annotations into `rgb / target / ignore` triplets.

Large images are sliced into overlapping crops. Saved lines become target masks, ignore points help define excluded regions, and export metadata is written alongside train/test outputs.

## Training Service

`unet_training_service.py` owns the local U-Net lifecycle.

It loads exported triplets, builds the selected model preset, runs training and validation, saves the checkpoint and summary files, and performs full-image inference when proposal caches need to be rebuilt.

## Proposal Cache

`cached_proposals.py` and the cache-related paths in `project_paths.py` support per-image proposal storage.

A cache stores model-derived candidate points, scores, and supporting data so the editor can reopen images quickly without recomputing every overlay on each view refresh.

## Interactive Review Loop

The project is designed as a short human-in-the-loop cycle:

1. annotate a few structures with lines
2. export triplets
3. retrain locally
4. reopen the same images
5. review faster with ranked continuation hints

The value of the prototype is not only model accuracy. It is the workflow loop where each annotation pass can make the next pass more efficient.
