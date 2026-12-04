# manim_gnn — Manim Utilities for Graph Neural Network Animations

A Python toolkit of reusable [Manim Community](https://www.manim.community/) functions for animating Graph Neural Network (GNN) concepts—including message passing, attention weights, $K$-hop receptive fields, feature vectors, latent embeddings, and spiking dynamics—along with ready-to-render demo scenes and interactive [Manim Slides](https://manim-slides.eertmans.be/) presentations.

## Repository Structure

| Path | Description |
| :--- | :--- |
| `gnn_utils.py` | Reusable animation primitives for graph layouts, message passing, GAT attention weights, feature bars, 2D embedding plots, spiking raster plots, membrane potential gauges, directed/hierarchical attention connectomes, animated heatmaps, spatial pooling, and virtual pathway lesions. |
| `gnn_basics.py` | Foundational GNN scenes: `GraphRepresentation`, `MessagePassing`, `ReceptiveField`, and `FCNetworkToMessagePassing`. |
| `gnn_examples.py` | Reference demos and full-feature showcases: `UtilityDemoScene`, `GraphTransformationDemo`, `AdvancedGNNShowcase`, `SpikingGNNShowcase`, and `HierarchicalGNNShowcase`. |
| `spiking_gnn_slides.py` | Standalone Manim Slides presentation (`ParallelSpikeTrainsSlides`) transitioning from a single spiking neuron to a 5-node parallel raster plot. |
| `notebook_test_animations.ipynb` | Interactive Jupyter notebook for prototyping animations with `%%manim`. |
| `extract_frame.py` | Helper script to export individual PNG frames from rendered `.mp4` videos. |
| `debug_scripts/` | Standalone scratch scripts used to debug node coloring and spike revert transitions. |
| `pyrefly.toml` | Static type-checking configuration for Pyrefly (`basic` preset, Python 3.10). |
| `requirements.txt` | Python package dependencies. |

## Setup

Create a dedicated Conda environment with `ffmpeg` and install the Python dependencies:

```bash
conda create -n manim-gnn python=3.10 -y
conda activate manim-gnn
conda install -c conda-forge ffmpeg -y
pip install -r requirements.txt
```

## Rendering Scenes

Render outputs are written to `media/` (ignored by Git). Use `-ql` for fast low-quality previews (480p15) and `-qh` for high-quality renders (1080p60).

### Showcase Demos (`gnn_examples.py`)

```bash
# Low-quality preview
manim -ql gnn_examples.py AdvancedGNNShowcase SpikingGNNShowcase HierarchicalGNNShowcase

# High-quality 1080p60
manim -qh gnn_examples.py AdvancedGNNShowcase SpikingGNNShowcase HierarchicalGNNShowcase
```

* **`AdvancedGNNShowcase`**: Demonstrates automatic NetworkX layout (`kamada_kawai`), $K$-hop BFS receptive field waves, subgraph dimming, glowing target nodes, GAT attention weights ($\alpha_{ij}$) with weight-scaled traveling orbs, animated mini feature bars, and a side-by-side 2D latent embedding clustering plot.
* **`SpikingGNNShowcase`**: Demonstrates Leaky Integrate-and-Fire (LIF) membrane potential integration, sub-threshold leak, threshold firing and reset around a node, and event-driven parallel spike trains with synchronized raster recording and outgoing synaptic pulses.
* **`HierarchicalGNNShowcase`**: Demonstrates anatomical compartment frames, scatter sum-pooling across three spatial tiers (`Level 0 -> 1 -> 2`), curved bidirectional attention graphs with self-loops synced to block-diagonal heatmaps (`Σ = 1.00` receiver columns), and *in silico* unilateral pathway lesions with blocked pulses and restoration.

### Foundational GNN Scenes (`gnn_basics.py`)

```bash
manim -qh gnn_basics.py GraphRepresentation
manim -qh gnn_basics.py MessagePassing
manim -qh gnn_basics.py ReceptiveField
manim -qh gnn_basics.py FCNetworkToMessagePassing
```

### Interactive Slides (`spiking_gnn_slides.py`)

```bash
# Render slides
manim -qh spiking_gnn_slides.py ParallelSpikeTrainsSlides

# Export to PowerPoint
python -m manim_slides convert ParallelSpikeTrainsSlides slides.pptx

# Export to self-contained interactive RevealJS HTML
python -m manim_slides convert ParallelSpikeTrainsSlides slides.html --one-file
```

### Jupyter Notebook

When running `notebook_test_animations.ipynb` in the `manim-gnn` kernel, execute the first cell (`from manim import *`) before running any `%%manim` cells so IPython registers the Manim cell magic.

## `gnn_utils.py` Primitives

Most animation helpers accept `play=True` (executes `scene.play(...)` immediately) or `play=False` (returns a list of Manim `Animation` objects for composition inside a single `self.play(...)`).

* **Layout & Styling**
  * `compute_nx_layout(vertices, edges, algorithm="spring", scale=2.5, center=ORIGIN, seed=42)` — NetworkX layouts (`spring`, `kamada_kawai`, `circular`, `shell`, `spectral`) scaled to 3D Manim coordinates.
  * `create_styled_graph(...)`, `create_glowing_node(...)`
  * `highlight_nodes(...)`, `highlight_edges(...)`, `dim_inactive_subgraph(...)`, `reset_graph_style(...)`
* **Message Passing & Attention**
  * `animate_message_passing(...)` — simple dot aggregation from neighbors to a target node.
  * `pulse_edges(..., style="both", ball_radius=0.085, fade_into_target=True, fade_from_source=True)` — directional `ShowPassingFlash`, traveling glowing orb, or both, with perimeter-based fade-in/fade-out.
  * `animate_weighted_messages(...)` — GAT-style edge thickness/opacity scaling, floating weight badges, and weight-scaled traveling orbs.
  * `animate_k_hop_wave(...)` — BFS $K$-hop neighborhood wave animation.
* **Feature & Latent Space Visualization**
  * `attach_feature_vector(...)` — numeric column matrix next to a node.
  * `attach_feature_bars(...)` & `update_feature_bars(...)` — signed colored mini bar charts with smooth `Transform` updates.
  * `create_embedding_scatter(...)` & `update_embedding_scatter(...)` — 2D latent-space scatter plot paired with graph message passing.
* **Spiking GNN (SGNN) & Temporal Dynamics**
  * `create_raster_plot(...)` — multi-row parallel spike-train raster timelines with `.n2p(node_id, t)` lookup.
  * `animate_spike_event(..., propagate_edges=False)` — synchronized node flashes, safe resting-color revert, raster ticks, and optional outgoing synaptic pulses.
  * `attach_membrane_gauge(...)` & `update_membrane_potential(...)` — circular perimeter-locked membrane potential arc ($V_m$) supporting charge, leak, threshold flash, and reset.
* **Directed & Hierarchical Attention Connectomes**
  * `create_directed_graph(...)`, `update_directed_weights(...)`, & `pulse_directed_edges(...)` — directed graphs with curved opposing bidirectional arrows, oriented self-loops, matrix/dict weight updates (`A[sender_i, receiver_j]`), and directional (or lesion-blocked) pulses.
  * `create_attention_heatmap(...)`, `update_attention_heatmap(...)`, & `highlight_heatmap_column(...)` — animated sender-row / receiver-column attention matrices with masked zero cells, regional block outlines, and normalized receiver-column highlights.
  * `create_compartment_box(...)` & `animate_hierarchical_pooling(...)` — labeled solid/dashed anatomical compartment boxes and curved scatter sum-pooling streams across spatial tiers.
  * `animate_edge_lesion(...)` & `restore_lesioned_edges(...)` — *in silico* surgical edge severing (cut `×` markers, dashed remnants, blocked pulses) and reversible pathway restoration.

### Quick Example

```python
from manim import *
import gnn_utils

class QuickGATExample(Scene):
    def construct(self):
        self.camera.background_color = "#0f172a"
        vertices = [1, 2, 3, 4]
        edges = [(1, 2), (1, 3), (1, 4)]
        layout = gnn_utils.compute_nx_layout(vertices, edges, algorithm="spring", scale=2.0)

        graph = gnn_utils.create_styled_graph(vertices, edges, layout)
        self.play(Create(graph))

        bars = gnn_utils.attach_feature_bars(self, graph, 1, [0.2, -0.4, 0.5], direction=UP)
        labels = gnn_utils.animate_weighted_messages(
            self, graph, target_node=1, neighbor_weights={2: 0.6, 3: 0.3, 4: 0.1}
        )
        gnn_utils.update_feature_bars(self, bars, [0.8, 0.3, 0.7])
        self.wait(0.5)
```

## Notes

* Generated artifacts (`media/`, `slides/`, `slides.html`, `slides.pptx`, `*.log`, `.vscode/`) are excluded via `.gitignore`.
* Static analysis is configured via `pyrefly.toml` (`preset = "basic"`, targeting Python 3.10).
