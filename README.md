# Preface

This project is not meant to be a finished product. It is a compact demonstration of ideas for building surprisingly capable models with very little annotation.

It is also not a copy of my current production-style project. No code, modules, or legacy implementation details were reused from that codebase. Everything here was written from scratch for this standalone mini-project.

Some of the ideas are intentionally simplified versions of patterns I use in a real project, but the implementation in this repository is independent and purpose-built for a small, easy-to-understand demo.

The core idea is that the annotation tool itself is retrained in a loop and gradually becomes more useful. In practice, this means a user can build a strong model relatively quickly instead of spending time on large-scale manual labeling from the start.

Just as important, the user can see the model's real usefulness interactively inside the editor. That is often more valuable than isolated ML metrics: if the model already helps in practice and makes few mistakes, it may already be good enough, and there is no reason to waste effort annotating thousands of additional images.

# Human-in-the-Loop Basic Ideas

This project explores a line-first annotation workflow for computer vision review, where a lightweight local model learns from previous edits and helps with the next pass.

Instead of drawing full masks by hand, the user saves line annotations, exports them into `rgb / target / ignore` training triplets, retrains a local U-Net, and brings the model back into the same editor as ranked next-point suggestions.

## Why It Is Interesting

Many annotation tools rely on masks, polygons, or dense manual tracing. This project explores a lighter loop:

- the user saves line segments instead of full masks
- the system converts those lines into `rgb / target / ignore` triplets
- a local U-Net learns from those triplets and proposes likely next points
- the next review pass becomes faster because the model starts offering useful continuations

The value is the loop itself: minimal supervision, quick retraining, and immediate interactive feedback in the same tool.

## What The Editor Does

- loads `rgb_*.tif` source images
- stores line annotations and ignore points per image
- shows ranked red proposal points when a trained model is available
- rebuilds stale proposal caches automatically when the model changes
- exports line-based supervision into train/test triplets
- retrains one of three staged U-Net presets: `small`, `medium`, `max`

## Demo Snapshots

Tracing sequence in the editor:

Step 1. Start from the current image and place the first line segments.

![Tracing step 1](assets/readme/trace-step-1.png)

Step 2. Continue the contour with model-guided suggestions and interactive corrections.

![Tracing step 2](assets/readme/trace-step-2.png)

Step 3. Refine the shape while the editor keeps the next suggestion focused on the current tracing path.

![Tracing step 3](assets/readme/trace-step-3.png)

Step 4. Finish the tracing pass with a cleaner contour and less manual searching for the next point.

![Tracing step 4](assets/readme/trace-step-4.png)

Slicing and training:

The same workflow exports `rgb / target / ignore` triplets, slices them into training crops, and retrains the local U-Net in one console flow.

![Training and slicing](assets/readme/training-slicing.png)

## Workflow

1. Open an image and draw line segments around the structure of interest.
2. Add blue ignore points where the model should not learn from ambiguous background.
3. Mark annotated images as done and export training triplets.
4. Retrain the local U-Net from exported `rgb / target / ignore` crops.
5. Reopen images and let the editor rebuild proposal caches from the new model.
6. Accept useful red proposal points into the next annotation chain and repeat.
  
## Data And Public Release Notes

- This repository does not assume private services or remote APIs.
- Source images are expected locally and may be excluded from the public repo depending on dataset rights and licensing.
- Generated training triplets, proposal caches, and trained weights are runtime artifacts and do not need to be versioned.
- README screenshots are included as lightweight visual proof of the interactive workflow.

## Current Limitations

- The project is optimized for a local Windows workflow.
- The training loop assumes a user-managed Python environment with ML dependencies installed.
- The workflow is line-first by design; it is not a general-purpose polygon annotation suite.
