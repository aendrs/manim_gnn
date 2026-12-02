from manim import *
import gnn_utils
import numpy as np

class ParallelSpikeTrains(Scene):
    def construct(self):
        # 1. Setup White Background and Colors
        self.camera.background_color = WHITE
        NEURON_RESTING = "#1e3a8a"  # Deep navy blue
        TIMELINE_COLOR = "#475569"  # Slate/charcoal gray
        SPIKE_COLOR = "#ef4444"     # Red spikes

        # 2. Initial single neuron and single timeline
        neuron = Circle(radius=0.4, color=NEURON_RESTING, stroke_width=4)
        neuron.shift(LEFT * 3)

        timeline = NumberLine(x_range=[0, 10, 1], length=7, color=TIMELINE_COLOR)
        timeline.shift(RIGHT * 1.5)

        self.play(Create(neuron), Create(timeline))

        # 3. First single neuron spike sequence (We skip to make it fast)
        self.wait(0.5)

        # 4. Clean up single timeline
        self.play(FadeOut(timeline), run_time=0.5)

        # 5. Setup the 5-node Graph
        vertices = [1, 2, 3, 4, 5]
        edges = [(1, 2), (1, 5), (2, 3), (3, 4), (4, 5), (2, 5)]
        
        layout = {
            1: np.array([-4.5, 0, 0]),
            2: np.array([-3.2, 1.2, 0]),
            3: np.array([-1.9, 1.2, 0]),
            4: np.array([-1.2, 0, 0]),
            5: np.array([-2.5, -1.2, 0])
        }

        graph = gnn_utils.create_styled_graph(
            vertices, edges, layout,
            default_color=NEURON_RESTING,
            default_edge_color=TIMELINE_COLOR
        )

        timelines = VGroup()
        for i in range(1, 6):
            line = NumberLine(x_range=[0, 10, 1], length=5.5, color=TIMELINE_COLOR)
            line.move_to(RIGHT * 3.2 + UP * (2.2 - 0.9 * i))
            timelines.add(line)

        # 7. TRANSITION
        other_vertices = VGroup(*[graph.vertices[v] for v in [2, 3, 4, 5]])
        graph_edges = VGroup(*graph.edges.values())
        
        self.play(
            Transform(neuron, graph.vertices[1]),
            FadeIn(other_vertices),
            FadeIn(timelines),
            run_time=0.5
        )
        self.play(Create(graph_edges), run_time=0.5)

        # Swap behind the scenes (with the duplicates cleanup)
        self.remove(neuron, other_vertices, graph_edges)
        self.add(graph)

        # 8. Define parallel spike trains for each node
        node_spikes = {
            1: [1.5],
            2: [0.8],  # Node 2 spikes at 0.8
            3: [2.0],
            4: [1.0],
            5: [2.5]
        }

        unique_times = sorted(list(set(t for spikes in node_spikes.values() for t in spikes)))
        all_raster_spikes = VGroup()

        # 10. Run parallel spike loop (Animating correctly!)
        for t in unique_times:
            active_nodes = [n for n, spikes in node_spikes.items() if t in spikes]

            active_spikes = VGroup()
            flash_anims = []
            color_active_anims = []

            for n in active_nodes:
                tick = Line(timelines[n-1].n2p(t), timelines[n-1].n2p(t) + UP*0.5, color=SPIKE_COLOR)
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
                        rate_func=smooth
                    )
                )
                color_active_anims.append(
                    graph.vertices[n].animate(rate_func=rush_from).set_fill_color(YELLOW_E)
                )

            # Print Node 2 color before spike
            if t == 0.8:
                print(f"BEFORE SPIKE (t={t}): Node 2 color is {graph.vertices[2].get_fill_color()}")

            # 1. Play the color active transition
            self.play(
                Create(active_spikes),
                *flash_anims,
                *color_active_anims,
                run_time=0.2
            )

            # Print Node 2 color during spike (while it is active)
            if t == 0.8:
                print(f"DURING ACTIVE SPIKE (t={t}): Node 2 color is {graph.vertices[2].get_fill_color()}")

            # 2. CONSTRUCT the revert animations AFTER the first play call finishes
            color_revert_anims = []
            for n in active_nodes:
                color_revert_anims.append(
                    graph.vertices[n].animate.set_fill_color(NEURON_RESTING)
                )

            # 3. Play the revert transition
            self.play(
                *color_revert_anims,
                run_time=0.1
            )

            # Print Node 2 color after revert
            if t == 0.8:
                print(f"AFTER REVERT (t={t}): Node 2 color is {graph.vertices[2].get_fill_color()}")
