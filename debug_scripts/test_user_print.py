from manim import *
import gnn_utils
import numpy as np

class TestUserCodeSpikePrint(Scene):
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

        print(f"BEFORE: Node 2 color is {graph.vertices[2].get_fill_color()}")

        self.play(
            graph.vertices[2].animate(rate_func=rush_from).set_fill_color(YELLOW_E),
            run_time=0.3
        )

        print(f"AFTER: Node 2 color is {graph.vertices[2].get_fill_color()}")
