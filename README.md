# Sky Pixel Detection

A computer vision project for detecting and segmenting sky regions from outdoor images using Python and OpenCV.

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
- Matplotlib

## Suggested Structure

- `src` stores the segmentation pipeline and evaluation scripts
- `docs` stores the technical report and supporting writeups
- `results` stores generated masks, charts, and sample outputs
- `assets` stores images used in the README or portfolio presentation

## Project Summary

This project explores sky segmentation in outdoor scenes using classical computer vision techniques instead of deep learning. The workflow combines gradient-based analysis, border optimization, and post-processing to produce binary segmentation masks, then measures performance against ground-truth labels from the SkyFinder dataset using IoU.

## Next Steps

1. Move your source files into `src`.
2. Move your report into `docs`.
3. Add sample output images into `results` or `assets`.
4. Update this README with setup instructions, example results, and screenshots once the files are in place.
