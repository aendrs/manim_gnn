"""
GNN Basics Animation Script

This script defines the core animation scenes to explain Graph Neural Network basics.
It uses gnn_utils.py to handle graph styling, highlighting, and message passing animations.
"""

from manim import *
import numpy as np
import gnn_utils

class GraphRepresentation(Scene):
    """
    Scene 1: Introduction to Graph Representation.
    
    Explains nodes, edges, connectivity structures, and how features (h_v) 
    are represented as vectors stored within nodes.
    """
    def construct(self):
        # Set up a Slate dark background
        self.camera.background_color = "#0f172a"
        
        # Snappy title fade-in
        title = Text("What is a Graph?", font_size=40, color=WHITE).to_edge(UP)
        self.play(FadeIn(title, run_time=0.4))
        self.wait(0.5)
        
        # Define vertices and edges
        vertices = [1, 2, 3, 4, 5]
        edges = [(1, 2), (1, 3), (1, 4), (2, 3), (3, 5), (4, 5)]
        
        # Positions for a nice spread layout
        layout = {
            1: np.array([0, 1.2, 0]),
            2: np.array([-2, 0.2, 0]),
            3: np.array([-0.5, -1.2, 0]),
            4: np.array([2, 0.2, 0]),
            5: np.array([1, -1.5, 0])
        }
        
        # Create and draw Graph using the utility function
        graph = gnn_utils.create_styled_graph(vertices, edges, layout)
        self.play(Create(graph, run_time=1.0))
        self.wait(0.5)
        
        # Explain node feature concept
        subtitle = Text("Each node has a Feature Vector (h_v)", font_size=28, color="#38bdf8").next_to(title, DOWN)
        self.play(FadeIn(subtitle, run_time=0.4))
        
        # Attach feature matrices to nodes (1 and 2) using play=False to compose with node highlight animations
        f1 = gnn_utils.attach_feature_vector(self, graph, 1, [0.5, -1.2, 0.8], direction=UP, color="#ff79c6", play=False)
        f2 = gnn_utils.attach_feature_vector(self, graph, 2, [1.0, 0.2, -0.5], direction=LEFT, color="#818cf8", play=False)
        
        # Animate color highlights and matrices simultaneously
        self.play(
            *gnn_utils.highlight_nodes(self, graph, {1: "#ff79c6"}, play=False),
            FadeIn(f1, run_time=0.4),
            run_time=0.8
        )
        self.play(
            *gnn_utils.highlight_nodes(self, graph, {2: "#818cf8"}, play=False),
            FadeIn(f2, run_time=0.4),
            run_time=0.8
        )
        self.wait(1.0)
        
        # Explain edges representation
        edge_label = Text("Edges capture relationships", font_size=24, color="#64748b").to_edge(DOWN, buff=0.8)
        self.play(FadeIn(edge_label, run_time=0.4))
        
        # Highlight relationship edge (1,2)
        gnn_utils.highlight_edges(self, graph, [(1, 2)], color=YELLOW, width=6, run_time=0.6)
        self.wait(0.8)
        gnn_utils.highlight_edges(self, graph, [(1, 2)], color="#64748b", width=3, run_time=0.4)
        
        # Snappy fade-out clean up
        self.play(
            FadeOut(title, run_time=0.3),
            FadeOut(subtitle, run_time=0.3),
            FadeOut(edge_label, run_time=0.3),
            FadeOut(f1, run_time=0.3),
            FadeOut(f2, run_time=0.3),
            FadeOut(graph, run_time=0.3)
        )
        self.wait(0.5)

class MessagePassing(Scene):
    """
    Scene 2: Local Neighborhood Aggregation.
    
    Demonstrates target node v aggregating messages (feature representations) 
    from its local 1-hop neighborhood N(v), followed by combining/updating its state.
    """
    def construct(self):
        self.camera.background_color = "#0f172a"
        
        title = Text("Message Passing (Neighborhood Aggregation)", font_size=36, color=WHITE).to_edge(UP)
        self.play(FadeIn(title, run_time=0.4))
        self.wait(0.5)
        
        # Target node is 1 (center); direct neighbors are 2, 3, 4
        vertices = [1, 2, 3, 4]
        edges = [(1, 2), (1, 3), (1, 4)]
        
        layout = {
            1: np.array([0, 0, 0]),
            2: np.array([-2.5, 1.5, 0]),
            3: np.array([-0.5, -2, 0]),
            4: np.array([2.5, 0.5, 0])
        }
        
        # Create a graph with initial distinct colors for each node
        graph = gnn_utils.create_styled_graph(
            vertices,
            edges,
            layout=layout,
            vertex_config={
                1: {"fill_color": "#ff79c6", "radius": 0.35},
                2: {"fill_color": "#818cf8"},
                3: {"fill_color": "#34d399"},
                4: {"fill_color": "#fbbf24"}
            },
            default_edge_color="#475569",
            default_edge_width=4
        )
        
        labels = VGroup(
            Text("Target v", font_size=18, color=WHITE).next_to(graph.vertices[1], DOWN, buff=0.1),
            Text("Neighbor u1", font_size=18, color=WHITE).next_to(graph.vertices[2], UP, buff=0.1),
            Text("Neighbor u2", font_size=18, color=WHITE).next_to(graph.vertices[3], DOWN, buff=0.1),
            Text("Neighbor u3", font_size=18, color=WHITE).next_to(graph.vertices[4], UP, buff=0.1)
        )
        
        self.play(Create(graph, run_time=1.0), FadeIn(labels, run_time=0.4))
        self.wait(0.5)
        
        # Message passing animation
        step1_text = Text("1. Send 'messages' (features) from neighbors to Target v", font_size=24, color="#38bdf8").next_to(title, DOWN, buff=0.2)
        self.play(FadeIn(step1_text, run_time=0.4))
        
        # Animate dots moving simultaneously along the edges
        gnn_utils.animate_message_passing(self, graph, target_node=1, neighbors=[2, 3, 4], run_time=1.5)
        
        # Display aggregation mathematical expression
        formula = MathTex(
            r"a_v^{(k)} = \text{AGGREGATE}^{(k)} \left( \left\{ h_u^{(k-1)} : u \in \mathcal{N}(v) \right\} \right)",
            font_size=32
        ).to_edge(DOWN, buff=1.5)
        self.play(FadeIn(formula, run_time=0.4))
        self.wait(1.0)
        
        # Combine/Update step
        step2_text = Text("2. Update Target v's feature using the aggregated message", font_size=24, color="#a7f3d0").next_to(title, DOWN, buff=0.2)
        self.play(Transform(step1_text, step2_text, run_time=0.4))
        
        # Show Update Equation
        update_formula = MathTex(
            r"h_v^{(k)} = \text{UPDATE}^{(k)} \left( h_v^{(k-1)}, a_v^{(k)} \right)",
            font_size=32
        ).next_to(formula, DOWN, buff=0.3)
        
        # Target node updates color to blend neighbor state information
        self.play(
            FadeIn(update_formula, run_time=0.4),
            *gnn_utils.highlight_nodes(self, graph, {1: "#c084fc"}, play=False),
            run_time=1.0
        )
        self.wait(1.5)
        
        self.play(
            FadeOut(title, run_time=0.3),
            FadeOut(step1_text, run_time=0.3),
            FadeOut(graph, run_time=0.3),
            FadeOut(labels, run_time=0.3),
            FadeOut(formula, run_time=0.3),
            FadeOut(update_formula, run_time=0.3)
        )
        self.wait(0.5)

class ReceptiveField(Scene):
    """
    Scene 3: Receptive Fields and GNN Depth.
    
    Demonstrates how stacking multiple GNN message-passing layers expands
    the context (receptive field) of a node to capture K-hop neighbor features.
    """
    def construct(self):
        self.camera.background_color = "#0f172a"
        
        title = Text("Receptive Field & Multi-Layer GNNs", font_size=36, color=WHITE).to_edge(UP)
        self.play(FadeIn(title, run_time=0.4))
        self.wait(0.5)
        
        # 2-hop tree-like graph
        vertices = [1, 2, 3, 4, 5, 6, 7]
        edges = [(1, 2), (1, 3), (2, 4), (2, 5), (3, 6), (3, 7)]
        
        layout = {
            1: np.array([0, 1.5, 0]),
            2: np.array([-2, 0, 0]),
            3: np.array([2, 0, 0]),
            4: np.array([-3, -1.8, 0]),
            5: np.array([-1, -1.8, 0]),
            6: np.array([1, -1.8, 0]),
            7: np.array([3, -1.8, 0])
        }
        
        graph = gnn_utils.create_styled_graph(
            vertices,
            edges,
            layout=layout,
            default_color="#64748b",
            default_edge_color="#334155",
            default_edge_width=3
        )
        
        self.play(Create(graph, run_time=1.0))
        self.wait(0.5)
        
        # Target node highlight
        gnn_utils.highlight_nodes(self, graph, {1: "#ff79c6"}, run_time=0.6)
        
        explanation = Text("Let's look at target Node 1", font_size=22, color=WHITE).to_edge(DOWN, buff=0.8)
        self.play(FadeIn(explanation, run_time=0.4))
        self.wait(0.8)
        
        # Layer 1 neighborhood (1-hop neighbors: 2, 3)
        explanation2 = Text("Layer 1: Aggregates information from 1-hop neighbors (2, 3)", font_size=22, color="#38bdf8").to_edge(DOWN, buff=0.8)
        self.play(
            Transform(explanation, explanation2, run_time=0.4),
            *gnn_utils.highlight_nodes(self, graph, {2: "#38bdf8", 3: "#38bdf8"}, play=False),
            *gnn_utils.highlight_edges(self, graph, [(1, 2), (1, 3)], color="#38bdf8", width=5, play=False),
            run_time=1.0
        )
        self.wait(1.0)
        
        # Layer 2 neighborhood (2-hop neighbors: 4, 5, 6, 7)
        explanation3 = Text("Layer 2: Aggregates from 2-hop neighbors (4, 5, 6, 7) via 1-hop neighbors", font_size=22, color="#a7f3d0").to_edge(DOWN, buff=0.8)
        self.play(
            Transform(explanation, explanation3, run_time=0.4),
            *gnn_utils.highlight_nodes(self, graph, {4: "#a7f3d0", 5: "#a7f3d0", 6: "#a7f3d0", 7: "#a7f3d0"}, play=False),
            *gnn_utils.highlight_edges(self, graph, [(2, 4), (2, 5), (3, 6), (3, 7)], color="#a7f3d0", width=4, play=False),
            run_time=1.2
        )
        self.wait(1.5)
        
        # Summary text
        conclusion = Text("A K-layer GNN allows a node to collect context from its K-hop neighborhood", font_size=22, color=YELLOW).to_edge(DOWN, buff=0.8)
        self.play(Transform(explanation, conclusion, run_time=0.4))
        self.wait(2.0)
        
        self.play(
            FadeOut(title, run_time=0.3),
            FadeOut(graph, run_time=0.3),
            FadeOut(explanation, run_time=0.3)
        )
        self.wait(0.5)

class FCNetworkToMessagePassing(Scene):
    """
    Scene 4: Fully Connected Graph vs. Structured Local Graph.
    
    Contrasts a dense, fully connected complete graph structure (quadratic parameters, 
    all-to-all connectivity) with sparse, local structural message passing.
    """
    def construct(self):
        self.camera.background_color = "#0f172a"
        
        title = Text("Fully Connected Graph vs. Structured Message Passing", font_size=32, color=WHITE).to_edge(UP)
        self.play(FadeIn(title, run_time=0.4))
        self.wait(0.5)
        
        # Build complete graph (K5)
        vertices = [1, 2, 3, 4, 5]
        fc_edges = [
            (1, 2), (1, 3), (1, 4), (1, 5),
            (2, 3), (2, 4), (2, 5),
            (3, 4), (3, 5),
            (4, 5)
        ]
        
        pentagon_layout = {
            1: np.array([0, 1.8, 0]),
            2: np.array([1.7, 0.6, 0]),
            3: np.array([1.1, -1.3, 0]),
            4: np.array([-1.1, -1.3, 0]),
            5: np.array([-1.7, 0.6, 0])
        }
        
        # Create complete graph
        graph = gnn_utils.create_styled_graph(
            vertices,
            fc_edges,
            layout=pentagon_layout,
            default_edge_width=2
        )
        
        label_fc = Text("1. Fully Connected Graph (All-to-All)", font_size=22, color="#38bdf8").next_to(title, DOWN, buff=0.2)
        self.play(Create(graph, run_time=1.0), FadeIn(label_fc, run_time=0.4))
        self.wait(1.0)
        
        # Sparse configuration: keep only specific graph connections
        sparse_edges = [(1, 2), (1, 5), (2, 3), (3, 4), (4, 5)]
        removed_edges = [edge for edge in fc_edges if edge not in sparse_edges and (edge[1], edge[0]) not in sparse_edges]
        
        label_sparse = Text("2. Real-World Sparse Graph Structure", font_size=22, color="#a7f3d0").next_to(title, DOWN, buff=0.2)
        
        # Morph complete graph structure into the sparse structure
        animations = [
            Transform(label_fc, label_sparse, run_time=0.4),
            # Node target (pink), neighbor (purple), non-neighbor (gray) highlights
            *gnn_utils.highlight_nodes(self, graph, {
                1: "#ff79c6",
                2: "#818cf8",
                5: "#818cf8",
                3: "#64748b",
                4: "#64748b"
            }, play=False),
            # Fade out removed edges
            *gnn_utils.highlight_edges(self, graph, removed_edges, color="#0f172a", width=0, opacity=0, play=False),
            # Restructure active edges
            *gnn_utils.highlight_edges(self, graph, sparse_edges, color="#e2e8f0", width=3, play=False)
        ]
        
        self.play(*animations, run_time=1.2)
        self.wait(1.0)
        
        label_mp = Text("3. Message Passing: Target Node 1 aggregates only from neighbors (2, 5)", font_size=20, color=YELLOW).to_edge(DOWN, buff=0.8)
        self.play(FadeIn(label_mp, run_time=0.4))
        
        # Animate message dots flowing exclusively from neighbors 2 and 5 to target node 1
        gnn_utils.animate_message_passing(self, graph, target_node=1, neighbors=[2, 5], run_time=1.5)
        
        # Target node update
        gnn_utils.highlight_nodes(self, graph, {1: "#c084fc"}, run_time=0.4)
        
        # Display equations next to steps
        formula = MathTex(
            r"h_1^{(k)} = \text{UPDATE} \left( h_1^{(k-1)}, \text{AGGREGATE}(\{h_2^{(k-1)}, h_5^{(k-1)}\}) \right)",
            font_size=28
        ).next_to(label_mp, UP, buff=0.3)
        self.play(FadeIn(formula, run_time=0.4))
        self.wait(1.8)
        
        self.play(
            FadeOut(title, run_time=0.3),
            FadeOut(label_fc, run_time=0.3),
            FadeOut(label_mp, run_time=0.3),
            FadeOut(formula, run_time=0.3),
            FadeOut(graph, run_time=0.3)
        )
        self.wait(0.5)
