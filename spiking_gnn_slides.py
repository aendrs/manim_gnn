"""
Spiking GNN Interactive Slides

Standalone Manim Slides module promoted from notebook_test_animations.ipynb.
Demonstrates a single neuron spike train transitioning into a 5-node spiking
graph with synchronized parallel raster plots.

Usage (from the `manim-gnn` conda environment):
    Render low-quality preview:
        manim -ql spiking_gnn_slides.py ParallelSpikeTrainsSlides
    Render high-quality (1080p60):
        manim -qh spiking_gnn_slides.py ParallelSpikeTrainsSlides
    Export to PowerPoint / interactive HTML:
        python -m manim_slides convert ParallelSpikeTrainsSlides slides.pptx
        python -m manim_slides convert ParallelSpikeTrainsSlides slides.html --one-file
"""

from manim import *
from manim_slides.slide import Slide
import numpy as np
import gnn_utils


class ParallelSpikeTrainsSlides(Slide):
    """Interactive slide deck showing single-neuron to 5-node parallel spike trains."""

    def construct(self):
        # Automatically add a brief pause to let slide animations finish drawing
        self.wait_time_between_slides = 0.8

        # 1. Setup white background and color palette
        self.camera.background_color = WHITE
        NEURON_RESTING = "#1e3a8a"  # Deep navy blue
        TIMELINE_COLOR = "#475569"  # Slate/charcoal gray
        SPIKE_COLOR = "#ef4444"     # Red spikes

        # 2. Initial single neuron and single timeline
        neuron = Circle(radius=0.4, color=NEURON_RESTING, stroke_width=4)
        neuron.shift(LEFT * 3)

        timeline = NumberLine(
            x_range=[0, 10, 1],
            length=7,
            color=TIMELINE_COLOR,
            include_numbers=True,
        )
        timeline.shift(RIGHT * 1.5)
        if hasattr(timeline, "numbers"):
            timeline.numbers.set_color(TIMELINE_COLOR)

        self.play(Create(neuron), Create(timeline))

        # -----------------------------------------------------
        # SLIDE 1: Display initial neuron and timeline
        self.next_slide()
        # -----------------------------------------------------

        # 3. First single neuron spike sequence
        spike_times_1 = [1, 2.5, 4, 4.3, 7]
        spikes_1 = VGroup()

        for t in spike_times_1:
            spike = Line(
                timeline.n2p(t),
                timeline.n2p(t) + UP,
                color=SPIKE_COLOR,
                stroke_width=4,
            )
            spikes_1.add(spike)

            self.play(
                neuron.animate(rate_func=rush_from).set_color(YELLOW_E),
                Flash(
                    neuron,
                    color=YELLOW_E,
                    flash_radius=0.5,
                    num_lines=7,
                    line_length=0.4,
                    run_time=0.3,
                    rate_func=smooth,
                ),
                Create(spike),
                run_time=0.3,
            )
            self.play(neuron.animate.set_color(NEURON_RESTING), run_time=0.1)

        self.wait(0.5)

        # -----------------------------------------------------
        # SLIDE 2: Wait with the completed single-neuron spike train
        self.next_slide()
        # -----------------------------------------------------

        # 4. Clean up single timeline
        self.play(FadeOut(timeline), FadeOut(spikes_1), run_time=0.8)
        self.wait(0.2)

        # 5. Setup the 5-node Graph
        vertices = [1, 2, 3, 4, 5]
        edges = [(1, 2), (1, 5), (2, 3), (3, 4), (4, 5), (2, 5)]

        layout = {
            1: np.array([-4.5, 0, 0]),  # Shifted left to make room for raster plot
            2: np.array([-3.2, 1.2, 0]),
            3: np.array([-1.9, 1.2, 0]),
            4: np.array([-1.2, 0, 0]),
            5: np.array([-2.5, -1.2, 0]),
        }

        graph = gnn_utils.create_styled_graph(
            vertices,
            edges,
            layout,
            default_color=NEURON_RESTING,
            default_edge_color=TIMELINE_COLOR,
        )

        # 6. Setup 5 parallel timelines on the right (Raster Plot)
        timelines = VGroup()
        for i in range(1, 6):
            line = NumberLine(
                x_range=[0, 10, 1],
                length=5.5,
                color=TIMELINE_COLOR,
                include_numbers=(i == 5),  # Numbers only on bottom line
                stroke_width=2,
            )
            line.move_to(RIGHT * 3.2 + UP * (2.2 - 0.9 * i))

            if i == 5 and hasattr(line, "numbers"):
                line.numbers.set_color(TIMELINE_COLOR)

            label = Text(f"N{i}", font_size=16, color=TIMELINE_COLOR).next_to(
                line, LEFT, buff=0.2
            )
            timelines.add(VGroup(line, label))

        # 7. Transition from single neuron to 5-node graph + raster plot
        other_vertices = VGroup(*[graph.vertices[v] for v in [2, 3, 4, 5]])
        graph_edges = VGroup(*graph.edges.values())

        self.play(
            Transform(neuron, graph.vertices[1]),
            FadeIn(other_vertices),
            FadeIn(timelines),
            run_time=1,
        )
        self.play(Create(graph_edges), run_time=0.7)
        self.wait(0.5)

        # Swap behind the scenes so all subsequent references use `graph`
        self.remove(neuron, other_vertices, graph_edges)
        self.add(graph)

        # -----------------------------------------------------
        # SLIDE 3: GNN layout drawn, pause before spike sequences start
        self.next_slide()
        # -----------------------------------------------------

        # 8. Define parallel spike trains for each node
        node_spikes = {
            1: [1.5, 4.0, 4.4, 7.5],
            2: [0.8, 3.2, 6.0, 8.5],
            3: [2.0, 5.0, 7.5],
            4: [1.0, 4.5, 8.0],
            5: [2.5, 4.5, 6.0, 9.0],
        }

        # 9. Collect all unique spike timestamps chronologically
        unique_times = sorted(
            {t for spikes in node_spikes.values() for t in spikes}
        )
        all_raster_spikes = VGroup()

        # 10. Run parallel spike loop
        for t in unique_times:
            active_nodes = [n for n, spikes in node_spikes.items() if t in spikes]
            active_spikes = VGroup()
            flash_anims = []
            color_active_anims = []

            for n in active_nodes:
                tick = Line(
                    timelines[n - 1][0].n2p(t),
                    timelines[n - 1][0].n2p(t) + UP * 0.5,
                    color=SPIKE_COLOR,
                    stroke_width=4,
                )
                active_spikes.add(tick)
                all_raster_spikes.add(tick)

                flash_anims.append(
                    Flash(
                        graph.vertices[n],
                        color=YELLOW_E,
                        flash_radius=0.3,
                        num_lines=7,
                        line_length=0.4,
                        run_time=0.3,
                        rate_func=smooth,
                    )
                )
                color_active_anims.append(
                    graph.vertices[n].animate(rate_func=rush_from).set_fill_color(YELLOW_E)
                )

            # Trigger all spike events at time `t` together
            self.play(
                Create(active_spikes),
                *flash_anims,
                *color_active_anims,
                run_time=0.2,
            )

            # Revert active nodes back to resting color
            color_revert_anims = [
                graph.vertices[n].animate.set_fill_color(NEURON_RESTING)
                for n in active_nodes
            ]
            self.play(*color_revert_anims, run_time=0.1)

        # -----------------------------------------------------
        # SLIDE 4: Pause at the end to display complete GNN spike raster plot
        self.next_slide()
        # -----------------------------------------------------

        # 11. Final cleanup
        self.play(
            FadeOut(timelines),
            FadeOut(all_raster_spikes),
            FadeOut(graph),
            run_time=1.0,
        )
        self.wait(1)
