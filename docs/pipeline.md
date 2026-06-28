# Pipeline

```text
source image (`rgb_*.tif`)
  -> line annotations in the editor
  -> annotation JSON persisted per image
  -> `rgb / target / ignore` triplets exported from saved edits
  -> local U-Net retraining
  -> proposal cache written per image
  -> red continuation hints shown in the editor
  -> next annotation pass with updated assistance
```
