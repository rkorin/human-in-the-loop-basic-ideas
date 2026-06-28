# Use Cases And Flow

## Main Use Case

The main use case is iterative review of large images with line annotations and local model retraining.

The user does not start with a mature dataset. The expected workflow is:

- annotate a small set of images manually
- export those annotations into triplets
- retrain a local U-Net
- reopen images and use proposal points to accelerate the next pass

## Typical Session

### 1. Start from raw images

The project begins with source images in `solar-data/` and no trained model.

Initial state:

- source images exist
- annotation files may not exist yet
- proposal cache files may not exist yet
- no trained assist model is available

### 2. Create the first annotations

The user opens an image and saves line segments around the target structure.

Blue ignore points can be added to suppress uncertain areas during triplet generation.

### 3. Export triplets

After several images are annotated, the user opens the U-Net settings dialog and starts export plus retraining.

The export step:

- scans processed images
- keeps only images with saved lines
- slices large images into overlapping crops
- writes `rgb`, `target`, and `ignore` images into train/test folders

### 4. Retrain the model

The training console launches and retrains the selected U-Net preset from the exported triplets.

The resulting model is saved locally together with a training summary and export manifest.

### 5. Rebuild proposal caches on demand

When an image is opened after retraining, the editor checks whether the per-image proposal cache is stale.

If the current model is newer than the cache, the editor rebuilds:

- the probability map
- sparse candidate points
- ranked line-pair suggestions

### 6. Review with model assistance

The next review pass uses red proposal points as lightweight guidance.

The user can:

- accept useful proposal points
- continue drawing manually
- add ignore points
- save the image and move to the next item

### 7. Repeat the loop

The intended loop is:

1. annotate
2. export
3. retrain
4. reopen
5. review faster with proposal guidance

## Editor Interaction Summary

- left click starts or continues a line chain
- right click deletes a nearby saved line or finishes the active chain
- modifier-assisted right click adds blue ignore points
- `Space` accepts the default proposal point
- `Ctrl+Space` accepts the secondary proposal point
- `X` saves the current image and moves to the next pending one

## U-Net Dialog Summary

The dialog is responsible for:

- selecting the model regime
- setting crop size and crop step
- controlling NO:YES sampling
- choosing whether to keep a separate test split
- launching export plus retraining
- resetting generated U-Net outputs

## Expected Output Artifacts

- annotation JSON files per image
- proposal cache files per image
- exported train/test triplets
- a local U-Net checkpoint
- a training summary JSON file
- an export manifest JSON file
