# Bird Sound Classifier (PROJ0021 — Deep Learning)

A PyTorch-based bioacoustics project for classifying **49 European bird species** from their vocalizations using spectrogram representations and convolutional neural networks. Built for the **PROJ0021 Deep Learning** course at the University of Liège.

## Overview

Automated acoustic monitoring helps track avian biodiversity and climate-driven range shifts without relying solely on visual surveys. This repository contains the end-to-end Jupyter notebook covering metadata exploration, interactive recording mapping, audio denoising/segmentation, spectrogram generation, and CNN benchmarking.

## Dataset

- **Source:** [Xeno-canto](https://xeno-canto.org/) European recordings (49 species × 43 recordings = 2,107 audio files; high-quality A/B ratings, male songs, > 30s).
- **Split:** Stratified train/validation/test split grouped by recording to avoid data leakage (32,101 train / 7,243 val / 6,507 test spectrogram samples in the 3-second slice experiments).
- **Class Imbalance:** Handled via inverse-frequency class weights in `CrossEntropyLoss`.

## Pipeline

1. **Exploratory Data Analysis & Mapping:** Inspects metadata completeness, filters out non-species entries (`Sonus naturalis`), normalizes vocalization labels, and exports an interactive `Folium` map (`OUTPUT/BirdRecordingsMap.html`).
2. **Audio Preprocessing & Segmentation:** Applies amplitude envelope thresholding (`maximum_filter1d`), dynamic frequency-band estimation/filtering via Mel-band energy variance, merging of nearby vocal segments, and slicing into 3-second clips.
3. **Spectrogram Generation:** Parallelized (`joblib`) extraction of STFT spectrograms, Mel spectrograms, and MFCCs with `librosa`.
4. **Model Training & Evaluation:** Benchmarks architectures in PyTorch (`torch.nn` / `torchvision`), logs classification reports, and runs hyperparameter/seed sweeps (learning rate, weight decay, first-layer kernel size, and `AdaptiveAvgPool2d` output size).

## Key Results

### Spectrogram Representation (ResNet18, 5 epochs, seed 42, `lr=1e-4`, `wd=1e-4`, kernel `(5, 21)`)

| Representation | Train Acc | Val Acc | Test Acc |
| :--- | :---: | :---: | :---: |
| **Mel Spectrogram** | 0.903 | 0.669 | **0.705** |
| STFT | 0.937 | 0.641 | 0.629 |
| MFCC | 0.855 | 0.062 | 0.073 |

### Architecture Comparison (5 epochs, seed 42)

| Model | Train Acc | Val Acc | Test Acc | Macro/Avg F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Custom ResNet18** (1-ch input, `(5, 21)` conv) | 0.892 | 0.635 | **0.662** | **0.626** |
| Default ResNet18 (`weights=None`) | 0.941 | 0.642 | 0.637 | 0.596 |
| Custom CNN (`BirdSoundCNN`) | 0.691 | 0.586 | 0.588 | 0.560 |
| DenseNet (`DenseNetCustom`) | 0.607 | 0.486 | 0.487 | 0.457 |

A 50-epoch run of the tuned ResNet18 reached **70.54%** test accuracy.

## Repository Structure (Expected)

- `DATA/metadata.csv` & audio files *(not included; provide your Xeno-canto dataset)*
- `OUTPUT/` — cleaned metadata, segmented MP3s, generated spectrograms, Folium map, and CSV reports
- `models/` — saved PyTorch state dicts (`.pkl`)
- `Deep_Learning_Project_Report.pdf` — full project report and ablation tables

## Tech Stack

- **Deep Learning:** PyTorch, torchvision
- **Audio & Signal Processing:** librosa, soundfile, SciPy
- **Data & Visualization:** pandas, NumPy, scikit-learn, Matplotlib, seaborn, Altair, Folium, joblib

## Authors

Bruce Andriamampianina, Basile-Vladimir Fauconnier, and Arthur Graillet
