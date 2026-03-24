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

## Sample Results

Two sample images were exported through the current pipeline and saved under `results/samples`.

| Dataset | Sample image | IoU (%) | Note |
| --- | --- | ---: | --- |
| `623` | `20120901_084151.jpg` | 0.0000 | Failure case. The script flags this sample as likely non-daytime, which exposes a limitation in the day/night heuristic. |
| `684` | `20120603_004139.jpg` | 94.6312 | Strong segmentation result on the included SkyFinder sample. |

### Predicted Mask 623

![Predicted mask 623](results/samples/sample-623-predicted-mask.png)

### Skyline Overlay 623

![Skyline overlay 623](results/samples/sample-623-overlay.png)

### Predicted Mask 684

![Predicted mask 684](results/samples/sample-684-predicted-mask.png)

### Skyline Overlay 684

![Skyline overlay 684](results/samples/sample-684-overlay.png)

## Reported Results

The technical report evaluates average IoU across four SkyFinder datasets using sample sizes of 500, 1000, and 1500 images.

| Dataset | Average IoU (%) 500 | Average IoU (%) 1000 | Average IoU (%) 1500 |
| --- | ---: | ---: | ---: |
| `10917` | `89.6061` | `89.9858` | `89.2410` |
| `9730` | `50.2664` | `68.1195` | `71.9825` |
| `684` | `86.3988` | `86.7341` | `85.6804` |
| `623` | `66.2784` | `69.3539` | `69.7368` |

These reported results match the discussion in the report: dataset `10917` is consistently strong, `684` is stable above the 85% target, `9730` improves with larger samples, and `623` remains harder because the skyline is less distinct and the sky/ground colors are similar.

## Included Documentation

- Technical report: `docs/sky-pixel-detection-report.doc`

## Limitations

- Dataset `623` is more difficult because the skyline is less distinct and the sky/ground colors can be similar.
- Night images are harder to segment reliably because contrast and energy changes are weaker than in daytime scenes.
- Small or partially occluded sky regions remain challenging for this horizon-based approach compared with pixel-wise machine learning methods.
