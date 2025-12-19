# Tactile Slip Detection

A DSP-based slip detection system using STFT analysis of tactile sensor data to distinguish between intentional grip forces and slip events.

## Overview

This project implements a slip detection algorithm that:
- Applies high-pass filtering to isolate vibration signatures
- Uses Short-Time Fourier Transform (STFT) for frequency analysis
- Detects slip events by monitoring high-frequency energy content
- Visualizes the complete detection pipeline

## Prerequisites

- Anaconda or Miniconda installed on your system
- Python 3.12 or higher

## Setup

### 1. Create Conda Environment

```bash
conda create -n slip_detection python -y
```

### 2. Activate the Environment

```bash
conda activate slip_detection
```

### 3. Install Dependencies

```bash
conda install numpy scipy matplotlib -y
```

Alternatively, you can install via pip:

```bash
pip install numpy scipy matplotlib
```

## Running the Code

### Usage (Real Sensor Data)

To run with real tactile sensor data from a demo file:

```bash
python slip_detection.py --demo-path demos_peg_insertion/demo_0.npy --sampling-rate 100
```

#### Arguments

- `--demo-path`: Path to numpy array file containing real tactile sensor data (optional)
  - Expected format: 3D array that will be summed across spatial dimensions
- `--sampling-rate`: Sampling frequency in Hz (default: 100)

## Output

The script generates:

1. **slip_detection.png**: A comprehensive visualization with 4 subplots:
   - Signal components (ground truth)
   - Raw sensor input
   - STFT spectrogram
   - Detection output with threshold

2. **Console output**: Detection statistics including:
   - Threshold value
   - First detection time
   - Detection status (SUCCESS/FAILURE/MISSED)

## Algorithm Details

The detection pipeline consists of:

1. **High-pass filtering** (20 Hz cutoff, 4th order Butterworth)
2. **STFT** (Hann window, 32 samples, 24 overlap)
3. **Energy integration** (frequencies > 20 Hz)
4. **Threshold detection** (mean + 3σ, minimum 1.0)

## Project Structure

```
Slip_Detection/
├── slip_detection.py          # Main detection script
├── slip_detection.png          # Output visualization
├── demos_peg_insertion/        # Demo data (if available)
├── demos_whiteboard_erasing/   # Demo data (if available)
└── README.md                   # This file
└── docs/                      # Documentation
```

## Deactivating the Environment

When you're done:

```bash
conda deactivate
```

## Troubleshooting

### Import Errors
If you encounter import errors, ensure all dependencies are installed:
```bash
conda list
```

You should see numpy, scipy, and matplotlib in the list.

### Demo Data Not Found
If running with `--demo-path` and the file is not found, verify:
- The path is correct
- The file is a valid `.npy` file
- The file contains a numpy array

## Example Workflow

```bash
# Create and activate environment
conda create -n slip_detection python=3.10 -y
conda activate slip_detection

# Install dependencies
conda install numpy scipy matplotlib -y

# Run with synthetic data
python slip_detection.py

# Run with real data (if available)
python slip_detection.py --demo-path demos_peg_insertion/demo_0.npy

# View the output
open slip_detection.png  # macOS
# or
xdg-open slip_detection.png  # Linux
```

## Dataset Credit

This project uses data from the **Touch in the Wild** dataset:
- **Source**: [binghaohuang-robot/touch_in_the_wild-dataset](https://huggingface.co/datasets/binghaohuang-robot/touch_in_the_wild-dataset)
- **Platform**: Hugging Face Datasets
