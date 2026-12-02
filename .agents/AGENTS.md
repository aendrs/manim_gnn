# Project Rules & Context: manim_gnn

This file contains context and rules for the Antigravity agent assisting with the `manim_gnn` repository.

## Project Context
- **Purpose**: Building and rendering Graph Neural Network (GNN) animations and interactive slides using Manim and Manim Slides.
- **Python Environment**: Recommends a conda environment named `manim-gnn` (Python 3.10) with requirements listed in `requirements.txt`.
- **System Dependencies**: Requires `ffmpeg` installed on the system (run `conda install -c conda-forge ffmpeg` to install within the conda environment).

## Core Files
- [gnn_utils.py](file:///c:/Users/amendez/Documents/figures_etc/manim/gnn_utils.py): Utility functions for graph visualization.
- [gnn_basics.py](file:///c:/Users/amendez/Documents/figures_etc/manim/gnn_basics.py) & [gnn_examples.py](file:///c:/Users/amendez/Documents/figures_etc/manim/gnn_examples.py): GNN presentation structure and scenes.
- [spiking_gnn_slides.py](file:///c:/Users/amendez/Documents/figures_etc/manim/spiking_gnn_slides.py): Standalone Manim Slides scene (`ParallelSpikeTrainsSlides`) for spiking GNNs.
- [notebook_test_animations.ipynb](file:///c:/Users/amendez/Documents/figures_etc/manim/notebook_test_animations.ipynb): Interactive notebook used for test animations.
- [extract_frame.py](file:///c:/Users/amendez/Documents/figures_etc/manim/extract_frame.py): Script to extract individual video frames.
- [pyrefly.toml](file:///c:/Users/amendez/Documents/figures_etc/manim/pyrefly.toml): Pyrefly static type checker configuration.
- `debug_scripts/`: Scratch/debugging scripts (`test_nodes.py`, `test_print_color.py`, `test_user_code.py`, `test_user_print.py`).

## Agent Guidelines
1. **Media Artifacts**: Never track the `media/` directory in Git (already ignored in `.gitignore`).
2. **Execution**: When helping the user render videos, always ensure they are using the `manim-gnn` active conda environment and have `ffmpeg` available.
3. **Libraries**: Rely on `manim`, `numpy`, and `networkx` for graph rendering.
