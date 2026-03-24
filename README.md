# Sky Pixel Detection

A computer vision project for detecting and segmenting sky regions from outdoor images using Python and OpenCV.

## Overview

This project applies classical computer vision techniques to identify sky regions in outdoor images and generate binary segmentation masks. The implementation focuses on Sobel-gradient-based border detection, probability-based border optimization, and mask post-processing, then evaluates performance with Intersection over Union (IoU) against reference masks from the SkyFinder dataset.

## Features

- Detect sky regions from outdoor images
- Apply Sobel gradient operators for edge-aware analysis
- Use probability-based border optimization for segmentation refinement
- Generate binary sky masks with post-processing
- Evaluate segmentation quality with Intersection over Union (IoU)
- Document methodology, results, limitations, and analysis in a technical report

## Tech Stack

- Python
- OpenCV
- NumPy

## Project Structure

- `src/sky_detection.py` contains the segmentation pipeline and evaluation flow
- `docs/sky-pixel-detection-report.doc` contains the technical report
- `data/resources` stores the local SkyFinder image subsets used for processing
- `data/solution_mask` stores the reference segmentation masks
- `data/test` stores small sample test images
- `results` stores generated masks, charts, and sample outputs
- `assets` stores images used in the README or portfolio presentation

## How To Run

1. Create and activate a virtual environment.
2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Make sure the local dataset folders exist:
   - `data/resources`
   - `data/solution_mask`
4. Run the script:

```powershell
python src/sky_detection.py
```

The script prompts you to choose a dataset subfolder and the number of images to process.

## Dataset Note

The full image dataset under `data/resources` is intentionally ignored by git because it is large and should stay local. The smaller reference masks and sample files can remain in the repository.

## Sample Files Included

The repository includes a small tracked sample set under `assets/samples` so the project can be reviewed without downloading the full local dataset:

- `sample-input-623.jpg`
- `sample-input-684.jpg`
- `sample-mask-623.png`
- `sample-mask-684.png`

### Sample Input 623

![Sample input 623](assets/samples/sample-input-623.jpg)

### Reference Mask 623

![Reference mask 623](assets/samples/sample-mask-623.png)

### Sample Input 684

![Sample input 684](assets/samples/sample-input-684.jpg)

### Reference Mask 684

![Reference mask 684](assets/samples/sample-mask-684.png)

## Included Documentation

- Technical report: `docs/sky-pixel-detection-report.doc`

## Next Improvements

1. Add sample output masks or screenshots to `results`.
2. Add a short comparison table of IoU results to this README.
3. Refactor the script into smaller modules if you want a cleaner portfolio presentation.
