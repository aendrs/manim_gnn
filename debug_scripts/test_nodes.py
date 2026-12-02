from manim import *
import gnn_utils
import numpy as np

class TestUserCodeSpike(Scene):
    def construct(self):
        self.camera.background_color = WHITE
        NEURON_RESTING = "#1e3a8a"
        TIMELINE_COLOR = "#475569"
        SPIKE_COLOR = "#ef4444"

        # Setup the 5-node Graph
        vertices = [1, 2, 3, 4, 5]
        edges = [(1, 2), (1, 5), (2, 3), (3, 4), (4, 5), (2, 5)]
        layout = {
            1: np.array([-3.5, 0, 0]),
            2: np.array([-2.2, 1.2, 0]),
            3: np.array([-0.9, 1.2, 0]),
            4: np.array([-0.2, 0, 0]),
            5: np.array([-1.5, -1.2, 0])
        }
        graph = gnn_utils.create_styled_graph(
            vertices, edges, layout,
            default_color=NEURON_RESTING,
            default_edge_color=TIMELINE_COLOR
        )
        self.add(graph)

        # Setup 5 parallel timelines
        timelines = VGroup()
        for i in range(1, 6):
            line = NumberLine(
                x_range=[0, 10, 1],
                length=5.5,
                color=TIMELINE_COLOR,
                include_numbers=(i == 5),
                stroke_width=2
            )
            line.move_to(RIGHT * 3.2 + UP * (2.2 - 0.9 * i))
            timelines.add(line)
        self.add(timelines)

        # At t = 0.8, Node 2 spikes.
        # Let's perform just that one spike and stop.
        t = 0.8
        tick = Line(
            timelines[1].n2p(t),
            timelines[1].n2p(t) + UP * 0.5,
            color=SPIKE_COLOR,
            stroke_width=4
        )
        self.add(tick)

        self.play(
            graph.vertices[2].animate(rate_func=rush_from).set_fill_color(YELLOW_E),
            Flash(
                graph.vertices[2], 
                color=YELLOW_E, 
                flash_radius=0.3, 
                num_lines=7, 
                line_length=0.4, 
                run_time=0.3,
                rate_func=smooth
            ),
            run_time=0.3
        )
        # We don't revert the color, so it stays yellow for the frame output
