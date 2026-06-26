"""
GNN Animation Examples Script

This script provides reference examples showing how to use the gnn_utils.py 
library, write node aggregation steps, and design graph structural morphing 
(transforming graph shapes, coordinates, and connectivity dynamically).
"""

from manim import *
import numpy as np
import gnn_utils

class UtilityDemoScene(Scene):
    """
    Demonstration of basic helper library features.
    
    Shows graph instantiation, feature vector attachments, synchronized color
    highlighting, and simple local message passing.
    """
    def construct(self):
        self.camera.background_color = "#0f172a"
        
        title = Text("Manim GNN Utilities Demo", font_size=36, color=WHITE).to_edge(UP)
        self.play(FadeIn(title, run_time=0.4))
        self.wait(0.5)
        
        # 1. Create a styled graph (simple 4-node ring)
        vertices = [1, 2, 3, 4]
        edges = [(1, 2), (2, 3), (3, 4), (4, 1)]
        layout = {
            1: np.array([-1.5, 1.0, 0]),
            2: np.array([1.5, 1.0, 0]),
            3: np.array([1.5, -1.0, 0]),
            4: np.array([-1.5, -1.0, 0])
        }
        
        graph = gnn_utils.create_styled_graph(vertices, edges, layout, default_color="#38bdf8")
        self.play(Create(graph, run_time=1.0))
        self.wait(0.5)
        
        # 2. Attach feature vectors next to nodes (using play=False to construct without immediately rendering)
        f1 = gnn_utils.attach_feature_vector(self, graph, node_id=1, values=[0.1, 0.9], direction=LEFT, color="#ff79c6")
        f3 = gnn_utils.attach_feature_vector(self, graph, node_id=3, values=[-0.5, 1.2], direction=RIGHT, color="#34d399")
        self.wait(0.5)
        
        # 3. Highlight nodes and edges simultaneously (by composing play=False outputs into single play call)
        self.play(
            *gnn_utils.highlight_nodes(self, graph, {1: "#ff79c6", 3: "#34d399"}, play=False),
            *gnn_utils.highlight_edges(self, graph, [(1, 2), (2, 3)], color=YELLOW, width=5, play=False),
            run_time=0.8
        )
        self.wait(0.5)
        
        # 4. Animate message passing to node 2
        # Message dots automatically fetch the get_fill_color() of source neighbor nodes
        gnn_utils.animate_message_passing(self, graph, target_node=2, neighbors=[1, 3], run_time=1.5)
        
        # Highlight node 2 to reflect state updates
        gnn_utils.highlight_nodes(self, graph, {2: "#c084fc"}, run_time=0.4)
        self.wait(1.0)
        
        # Clean up
        self.play(
            FadeOut(title, run_time=0.3),
            FadeOut(graph, run_time=0.3),
            FadeOut(f1, run_time=0.3),
            FadeOut(f3, run_time=0.3)
        )
        self.wait(0.5)

class GraphTransformationDemo(Scene):
    """
    Demonstration of complex graph transformations.
    
    Shows how to animate graph vertices rearranging their physical layout coordinates,
    fading out deleted relationships, and overlaying newly added connections.
    """
    def construct(self):
        self.camera.background_color = "#0f172a"
        
        title = Text("Graph Structure Transformation", font_size=36, color=WHITE).to_edge(UP)
        self.play(FadeIn(title, run_time=0.4))
        self.wait(0.5)
        
        # Start state: A fully connected complete graph of 5 nodes (K5, 10 edges)
        vertices = [1, 2, 3, 4, 5]
        fc_edges = [
            (1, 2), (1, 3), (1, 4), (1, 5),
            (2, 3), (2, 4), (2, 5),
            (3, 4), (3, 5),
            (4, 5)
        ]
        
        circle_layout = {
            1: np.array([0, 1.5, 0]),
            2: np.array([1.4, 0.5, 0]),
            3: np.array([0.9, -1.1, 0]),
            4: np.array([-0.9, -1.1, 0]),
            5: np.array([-1.4, 0.5, 0])
        }
        
        graph = gnn_utils.create_styled_graph(
            vertices,
            fc_edges,
            layout=circle_layout,
            default_color="#64748b",
            default_edge_color="#475569",
            default_edge_width=2
        )
        
        label = Text("Fully Connected Graph (Circular Layout)", font_size=22, color="#64748b").next_to(title, DOWN, buff=0.2)
        self.play(Create(graph, run_time=1.0), FadeIn(label, run_time=0.4))
        self.wait(1.0)
        
        # Target state: Rearrange nodes to a Star Layout (Node 1 in center, others as leaves)
        star_layout = {
            1: np.array([0, 0, 0]),
            2: np.array([-2, 1.5, 0]),
            3: np.array([2, 1.5, 0]),
            4: np.array([-2, -1.5, 0]),
            5: np.array([2, -1.5, 0])
        }
        
        label_star = Text("Fully Connected Graph (Star Layout Representation)", font_size=22, color="#38bdf8").next_to(title, DOWN, buff=0.2)
        
        # Animate the change of layout. Manim automatically moves the nodes and stretches the edges!
        self.play(
            graph.animate.change_layout(star_layout),
            Transform(label, label_star, run_time=0.4),
            run_time=1.5
        )
        self.wait(0.8)
        
        # Highlight target node and neighbor nodes
        gnn_utils.highlight_nodes(self, graph, {
            1: "#ff79c6",
            2: "#38bdf8",
            3: "#38bdf8",
            4: "#38bdf8",
            5: "#38bdf8"
        }, run_time=0.6)
        self.wait(0.5)
        
        # Dim the non-neighborhood edges (edges between leaves) and highlight target edges (leaves to center)
        non_neighborhood_edges = [(2, 3), (2, 4), (2, 5), (3, 4), (3, 5), (4, 5)]
        neighborhood_edges = [(1, 2), (1, 3), (1, 4), (1, 5)]
        
        self.play(
            *gnn_utils.highlight_edges(self, graph, non_neighborhood_edges, color="#334155", width=1, opacity=0.3, play=False),
            *gnn_utils.highlight_edges(self, graph, neighborhood_edges, color="#38bdf8", width=4, opacity=1.0, play=False),
            run_time=0.8
        )
        self.wait(0.5)
        
        # Animate incoming messages from all neighbor nodes to center target node 1
        gnn_utils.animate_message_passing(self, graph, target_node=1, neighbors=[2, 3, 4, 5], run_time=1.5)
        
        # Target node updates color
        gnn_utils.highlight_nodes(self, graph, {1: "#c084fc"}, run_time=0.4)
        self.wait(1.0)
        
        # Clean up
        self.play(
            FadeOut(title, run_time=0.3),
            FadeOut(label, run_time=0.3),
            FadeOut(VGroup(*graph.vertices.values()), run_time=0.3),
            FadeOut(VGroup(*graph.edges.values()), run_time=0.3)
        )
        self.wait(0.5)
