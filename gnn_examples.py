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


class AdvancedGNNShowcase(Scene):
    """
    Comprehensive showcase of the expanded GNN primitives in `gnn_utils.py`:
    - `compute_nx_layout` (automatic NetworkX graph layout)
    - `animate_k_hop_wave` (BFS multi-hop receptive field waves)
    - `dim_inactive_subgraph` & `reset_graph_style`
    - `create_glowing_node` (layered halo spotlight)
    - `attach_feature_bars` & `update_feature_bars` (visual feature vectors)
    - `animate_weighted_messages` (GAT attention weights + directional pulses)
    - `create_embedding_scatter` & `update_embedding_scatter` (graph + 2D latent space)

    Render with:
        manim -ql gnn_examples.py AdvancedGNNShowcase
    """

    def construct(self):
        self.camera.background_color = "#0f172a"

        title = Text("GNN Primitives Showcase", font_size=36, color=WHITE).to_edge(UP)
        subtitle = Text(
            "1. NetworkX Layout + K-Hop Receptive Field Wave",
            font_size=22,
            color="#38bdf8",
        ).next_to(title, DOWN, buff=0.15)
        self.play(FadeIn(title), FadeIn(subtitle), run_time=0.5)

        # Two-community graph (Community A: 1,2,3; Community B: 4,5,6; bridge: 3-4)
        vertices = [1, 2, 3, 4, 5, 6]
        edges = [
            (1, 2), (1, 3), (2, 3),
            (3, 4),
            (4, 5), (4, 6), (5, 6),
        ]
        layout = gnn_utils.compute_nx_layout(
            vertices, edges, algorithm="kamada_kawai", scale=2.1, center=LEFT * 3.1 + DOWN * 0.3
        )

        graph = gnn_utils.create_styled_graph(
            vertices,
            edges,
            layout=layout,
            default_color="#64748b",
            default_edge_color="#334155",
            default_edge_width=3,
            default_radius=0.26,
        )
        node_labels = VGroup(
            *[
                Text(str(v), font_size=16, color=WHITE).move_to(graph.vertices[v].get_center())
                for v in vertices
            ]
        )
        self.play(Create(graph), FadeIn(node_labels), run_time=0.9)

        # 1. BFS K-hop wave from Node 3
        gnn_utils.animate_k_hop_wave(
            self,
            graph,
            start_node=3,
            max_hops=2,
            hop_colors=["#ff79c6", "#38bdf8", "#34d399"],
            run_time=0.7,
            wait_time=0.25,
        )

        # 2. Reset, spotlight Node 3's 1-hop neighborhood, add glowing halo + feature bars + GAT attention
        sub2 = Text(
            "2. GAT Attention Weights & Feature Bar Updates",
            font_size=22,
            color="#fbbf24",
        ).next_to(title, DOWN, buff=0.15)
        self.play(
            Transform(subtitle, sub2),
            *gnn_utils.reset_graph_style(self, graph, play=False),
            run_time=0.6,
        )

        # Highlight communities & dim inactive nodes outside Node 3's 1-hop neighborhood
        community_colors = {
            1: "#38bdf8", 2: "#38bdf8", 3: "#ff79c6",
            4: "#34d399", 5: "#34d399", 6: "#34d399",
        }
        self.play(
            *gnn_utils.highlight_nodes(self, graph, community_colors, play=False),
            *gnn_utils.dim_inactive_subgraph(
                self,
                graph,
                active_nodes=[1, 2, 3, 4],
                active_edges=[(1, 3), (2, 3), (3, 4)],
                dim_opacity=0.22,
                play=False,
            ),
            run_time=0.6,
        )

        glow = gnn_utils.create_glowing_node(
            graph.vertices[3].get_center(), color="#ff79c6", radius=0.26
        )
        bars_3 = gnn_utils.attach_feature_bars(
            self, graph, node_id=3, values=[0.3, -0.5, 0.2], direction=LEFT, buff=0.45, play=False
        )
        self.play(FadeIn(glow), FadeIn(bars_3), run_time=0.5)
        self.bring_to_front(node_labels)

        # Weighted GAT attention messages into Node 3
        weight_labels = gnn_utils.animate_weighted_messages(
            self,
            graph,
            target_node=3,
            neighbor_weights={1: 0.55, 2: 0.35, 4: 0.10},
            run_time=1.0,
        )

        # Update Node 3's feature bar chart after aggregation
        gnn_utils.update_feature_bars(self, bars_3, new_values=[0.85, 0.45, 0.70], run_time=0.7)
        self.wait(0.4)

        # 3. Dual-view: Graph + 2D Latent Embedding Space clustering
        sub3 = Text(
            "3. Dual-View: Message Passing Clusters Latent Embeddings",
            font_size=22,
            color="#34d399",
        ).next_to(title, DOWN, buff=0.15)
        self.play(
            Transform(subtitle, sub3),
            FadeOut(weight_labels),
            FadeOut(glow),
            FadeOut(bars_3),
            *gnn_utils.reset_graph_style(self, graph, node_color="#38bdf8", play=False),
            run_time=0.5,
        )
        gnn_utils.highlight_nodes(
            self,
            graph,
            {1: "#38bdf8", 2: "#38bdf8", 3: "#38bdf8", 4: "#34d399", 5: "#34d399", 6: "#34d399"},
            run_time=0.4,
        )

        scatter_colors = {
            1: "#38bdf8", 2: "#38bdf8", 3: "#38bdf8",
            4: "#34d399", 5: "#34d399", 6: "#34d399",
        }
        initial_emb = {
            1: (-1.4, -0.9),
            2: (1.1, 1.3),
            3: (0.2, -1.5),
            4: (-0.8, 1.2),
            5: (1.5, -0.6),
            6: (-1.6, 0.3),
        }
        clustered_emb = {
            1: (-1.2, 1.1),
            2: (-1.5, 0.6),
            3: (-0.7, 0.8),
            4: (0.8, -0.7),
            5: (1.4, -1.0),
            6: (1.1, -1.4),
        }

        scatter = gnn_utils.create_embedding_scatter(
            initial_emb,
            node_colors=scatter_colors,
            axes_origin=RIGHT * 3.3 + DOWN * 0.3,
            size=3.6,
            title_text="Latent Space (Layer 0 -> Layer 2)",
        )
        self.play(FadeIn(scatter), run_time=0.6)

        # Pulse all edges while embeddings smoothly separate into two clusters
        self.play(
            *gnn_utils.pulse_edges(self, graph, edges, color=YELLOW, width=5, play=False, run_time=1.2),
            *gnn_utils.update_embedding_scatter(self, scatter, clustered_emb, play=False, run_time=1.2),
            run_time=1.2,
        )
        self.wait(0.8)

        self.play(
            FadeOut(title),
            FadeOut(subtitle),
            FadeOut(graph),
            FadeOut(node_labels),
            FadeOut(scatter),
            run_time=0.5,
        )


class SpikingGNNShowcase(Scene):
    """
    Comprehensive showcase of the Spiking GNN (SGNN) primitives in `gnn_utils.py`:
    - `compute_nx_layout` (graph layout paired with raster plot)
    - `create_raster_plot` (parallel multi-neuron timelines)
    - `attach_membrane_gauge` & `update_membrane_potential` (integrate, leak, fire & reset)
    - `pulse_edges` (incoming synaptic pulses)
    - `animate_spike_event` (synchronized spike flashes, ticks, and outgoing edge propagation)

    Render with:
        manim -ql gnn_examples.py SpikingGNNShowcase
    """

    def construct(self):
        self.camera.background_color = WHITE
        NEURON_RESTING = "#1e3a8a"
        TIMELINE_COLOR = "#475569"
        SPIKE_COLOR = "#ef4444"

        title = Text("Spiking GNN Primitives Showcase", font_size=34, color="#0f172a").to_edge(UP)
        subtitle = Text(
            "1. Membrane Potential Integration, Leak & Threshold Firing",
            font_size=20,
            color="#475569",
        ).next_to(title, DOWN, buff=0.15)
        self.play(FadeIn(title), FadeIn(subtitle), run_time=0.5)

        vertices = [1, 2, 3, 4, 5]
        edges = [(1, 2), (1, 5), (2, 3), (3, 4), (4, 5), (2, 5)]
        layout = gnn_utils.compute_nx_layout(
            vertices, edges, algorithm="circular", scale=1.7, center=LEFT * 3.1 + DOWN * 0.4
        )
        graph = gnn_utils.create_styled_graph(
            vertices,
            edges,
            layout=layout,
            default_color=NEURON_RESTING,
            default_edge_color=TIMELINE_COLOR,
            default_radius=0.28,
        )
        node_labels = VGroup(
            *[
                Text(str(v), font_size=16, color=WHITE).move_to(graph.vertices[v].get_center())
                for v in vertices
            ]
        )

        raster = gnn_utils.create_raster_plot(
            num_nodes=5,
            x_range=(0, 8, 1),
            length=5.2,
            origin=RIGHT * 3.1 + DOWN * 0.4,
            spacing=0.82,
            color=TIMELINE_COLOR,
        )

        self.play(Create(graph), FadeIn(node_labels), FadeIn(raster), run_time=0.9)

        # Attach membrane potential gauge to Node 1
        gauge_1 = gnn_utils.attach_membrane_gauge(
            graph, node_id=1, radius_offset=0.12, color="#0ea5e9", bg_color="#94a3b8"
        )
        self.play(FadeIn(gauge_1), run_time=0.4)

        # Step A: Incoming pulse from Node 2 charges Node 1 to 0.55
        gnn_utils.pulse_edges(self, graph, [(2, 1)], color="#f59e0b", width=6, run_time=0.5)
        gnn_utils.update_membrane_potential(self, gauge_1, level=0.55, threshold=1.0, run_time=0.4)

        # Step B: Sub-threshold leaky decay down to 0.35
        gnn_utils.update_membrane_potential(self, gauge_1, level=0.35, threshold=1.0, run_time=0.4)

        # Step C: Incoming pulse from Node 5 pushes Node 1 past threshold (1.05) -> fires & resets!
        gnn_utils.pulse_edges(self, graph, [(5, 1)], color="#f59e0b", width=6, run_time=0.5)
        fired = gnn_utils.update_membrane_potential(
            self, gauge_1, level=1.05, threshold=1.0, fire_color=YELLOW_E, run_time=0.4
        )
        if fired:
            all_ticks = gnn_utils.animate_spike_event(
                self,
                graph,
                active_nodes=[1],
                spike_color=YELLOW_E,
                resting_color=NEURON_RESTING,
                raster_plot=raster,
                t=1.0,
                tick_color=SPIKE_COLOR,
                propagate_edges=True,
                pulse_color="#f59e0b",
            )
        else:
            all_ticks = VGroup()

        # 2. Event-driven parallel spike trains with outgoing synaptic propagation
        sub2 = Text(
            "2. Event-Driven Parallel Spike Propagation & Raster Recording",
            font_size=20,
            color="#475569",
        ).next_to(title, DOWN, buff=0.15)
        self.play(Transform(subtitle, sub2), FadeOut(gauge_1), run_time=0.4)

        schedule = [
            (2.2, [2, 5]),
            (3.5, [3]),
            (4.8, [1, 4]),
            (6.2, [2, 3, 5]),
        ]
        for t, active in schedule:
            ticks = gnn_utils.animate_spike_event(
                self,
                graph,
                active_nodes=active,
                spike_color=YELLOW_E,
                resting_color=NEURON_RESTING,
                raster_plot=raster,
                t=t,
                tick_color=SPIKE_COLOR,
                propagate_edges=True,
                pulse_color="#f59e0b",
                run_time=0.22,
                revert_time=0.12,
            )
            all_ticks.add(*ticks)

        self.wait(0.8)
        self.play(
            FadeOut(title),
            FadeOut(subtitle),
            FadeOut(graph),
            FadeOut(node_labels),
            FadeOut(raster),
            FadeOut(all_ticks),
            run_time=0.5,
        )


class HierarchicalGNNShowcase(Scene):
    """
    Showcase and verification scene for the hierarchical & directed connectome
    primitives in `gnn_utils.py`:
    - `create_compartment_box` & `animate_hierarchical_pooling` (Level 0 -> 1 -> 2)
    - `create_directed_graph`, `update_directed_weights`, `pulse_directed_edges`
      (curved bidirectional arrows + self-loops)
    - `create_attention_heatmap`, `update_attention_heatmap`, `highlight_heatmap_column`
      (sender-row / receiver-column attention matrices with block-diagonal outlines)
    - `animate_edge_lesion` & `restore_lesioned_edges`
      (in silico unilateral pathway severing, blocked pulses, and restoration)

    Render with:
        manim -ql gnn_examples.py HierarchicalGNNShowcase
    """

    def construct(self):
        self.camera.background_color = WHITE
        VLPFC_COLOR = "#2563eb"  # Blue for vlPFC (45a, 46v)
        PMV_COLOR = "#ea580c"    # Orange for PMv (F5hand, F5mouth)
        TEXT_DARK = "#0f172a"
        TEXT_MUTED = "#475569"

        title = Text("Hierarchical Attention Connectome Showcase", font_size=32, color=TEXT_DARK)
        title.to_edge(UP, buff=0.35)
        subtitle = Text(
            "1. Anatomical Compartments & Spatial Pooling (Level 0 -> 1 -> 2)",
            font_size=20,
            color=TEXT_MUTED,
        ).next_to(title, DOWN, buff=0.14)
        self.play(FadeIn(title), FadeIn(subtitle), run_time=0.5)

        # ------------------------------------------------------------------
        # Stage 1: Three-tier anatomical compartments & hierarchical pooling
        # ------------------------------------------------------------------
        array_specs = [
            ("45a", -4.5, VLPFC_COLOR),
            ("46v", -1.5, VLPFC_COLOR),
            ("F5hand", 1.5, PMV_COLOR),
            ("F5mouth", 4.5, PMV_COLOR),
        ]

        l0_nodes_by_array = {}
        l0_boxes = VGroup()
        l1_nodes = {}

        for name, x_center, col in array_specs:
            # 4 representative micro-channels arranged in a 2x2 grid per array
            ch_dots = VGroup()
            offsets = [(-0.42, 0.25), (0.42, 0.25), (-0.42, -0.25), (0.42, -0.25)]
            for dx, dy in offsets:
                d = Dot(
                    point=np.array([x_center + dx, -2.0 + dy, 0.0]),
                    radius=0.11,
                    color=col,
                ).set_stroke(color=WHITE, width=1.2)
                ch_dots.add(d)
            l0_nodes_by_array[name] = ch_dots

            arr_box = gnn_utils.create_compartment_box(
                ch_dots,
                title=name,
                color=col,
                fill_opacity=0.08,
                buff=0.3,
                title_position="bottom",
                title_font_size=16,
            )
            l0_boxes.add(arr_box)

            l1_dot = Dot(
                point=np.array([x_center, -0.15, 0.0]),
                radius=0.34,
                color=col,
            ).set_stroke(color=TEXT_DARK, width=1.6)
            short_name = {"F5hand": "F5h", "F5mouth": "F5m"}.get(name, name)
            l1_lbl = Text(short_name, font_size=14, color=WHITE).move_to(l1_dot.get_center())
            l1_nodes[name] = VGroup(l1_dot, l1_lbl)

        vlpfc_outer = gnn_utils.create_compartment_box(
            [l0_boxes[0], l0_boxes[1]],
            title="vlPFC (Level 0)",
            color=VLPFC_COLOR,
            fill_opacity=0.03,
            buff=0.22,
            title_position="bottom",
            title_font_size=16,
            dashed=True,
        )
        pmv_outer = gnn_utils.create_compartment_box(
            [l0_boxes[2], l0_boxes[3]],
            title="PMv (Level 0)",
            color=PMV_COLOR,
            fill_opacity=0.03,
            buff=0.22,
            title_position="bottom",
            title_font_size=16,
            dashed=True,
        )

        l2_vlpfc = VGroup(
            Dot(point=np.array([-3.0, 1.55, 0.0]), radius=0.36, color=VLPFC_COLOR).set_stroke(
                color=TEXT_DARK, width=2.0
            ),
            Text("vlPFC", font_size=16, color=WHITE, weight=BOLD).move_to(
                np.array([-3.0, 1.55, 0.0])
            ),
        )
        l2_pmv = VGroup(
            Dot(point=np.array([3.0, 1.55, 0.0]), radius=0.36, color=PMV_COLOR).set_stroke(
                color=TEXT_DARK, width=2.0
            ),
            Text("PMv", font_size=16, color=WHITE, weight=BOLD).move_to(
                np.array([3.0, 1.55, 0.0])
            ),
        )

        all_l0_dots = VGroup(*l0_nodes_by_array.values())
        all_l1_nodes = VGroup(*l1_nodes.values())
        self.play(
            FadeIn(vlpfc_outer),
            FadeIn(pmv_outer),
            FadeIn(l0_boxes),
            FadeIn(all_l0_dots),
            FadeIn(all_l1_nodes),
            FadeIn(l2_vlpfc),
            FadeIn(l2_pmv),
            run_time=0.8,
        )

        # Pool Level 0 channels -> Level 1 arrays in parallel
        pool_l0_l1_anims = []
        for name, _, col in array_specs:
            pool_l0_l1_anims.extend(
                gnn_utils.animate_hierarchical_pooling(
                    self,
                    list(l0_nodes_by_array[name]),
                    l1_nodes[name][0],
                    color=col,
                    show_funnel=False,
                    play=False,
                    run_time=0.85,
                )
            )
        self.play(*pool_l0_l1_anims, run_time=0.85)

        # Pool Level 1 arrays -> Level 2 regional workspaces with visible funnel
        funnel_v = gnn_utils.animate_hierarchical_pooling(
            self,
            [l1_nodes["45a"][0], l1_nodes["46v"][0]],
            l2_vlpfc[0],
            color=VLPFC_COLOR,
            show_funnel=True,
            keep_funnel=True,
            pulse_target=True,
            run_time=0.75,
        )
        funnel_p = gnn_utils.animate_hierarchical_pooling(
            self,
            [l1_nodes["F5hand"][0], l1_nodes["F5mouth"][0]],
            l2_pmv[0],
            color=PMV_COLOR,
            show_funnel=True,
            keep_funnel=True,
            pulse_target=True,
            run_time=0.75,
        )
        self.wait(0.35)

        self.play(
            FadeOut(vlpfc_outer),
            FadeOut(pmv_outer),
            FadeOut(l0_boxes),
            FadeOut(all_l0_dots),
            FadeOut(all_l1_nodes),
            FadeOut(l2_vlpfc),
            FadeOut(l2_pmv),
            FadeOut(funnel_v),
            FadeOut(funnel_p),
            run_time=0.5,
        )

        # ------------------------------------------------------------------
        # Stage 2: Directed Level 1 Graph + Linked Block-Diagonal Heatmap
        # (Numbers from Figure 8B: Grasping Foraging -> Grasping Grooming)
        # ------------------------------------------------------------------
        sub2 = Text(
            "2. Directed Level 1 Routing & Block-Diagonal Heatmap (Foraging -> Grooming)",
            font_size=19,
            color=TEXT_MUTED,
        ).next_to(title, DOWN, buff=0.14)
        self.play(Transform(subtitle, sub2), run_time=0.4)

        l1_order = ["45a", "46v", "F5hand", "F5mouth"]
        l1_edges = [
            ("45a", "45a"),
            ("46v", "46v"),
            ("45a", "46v"),
            ("46v", "45a"),
            ("F5hand", "F5hand"),
            ("F5mouth", "F5mouth"),
            ("F5hand", "F5mouth"),
            ("F5mouth", "F5hand"),
        ]
        l1_layout = {
            "45a": np.array([-4.4, 0.85, 0.0]),
            "46v": np.array([-1.9, 0.85, 0.0]),
            "F5hand": np.array([-4.4, -1.55, 0.0]),
            "F5mouth": np.array([-1.9, -1.55, 0.0]),
        }

        mat_forage = np.array(
            [
                [0.33, 0.35, 0.00, 0.00],
                [0.67, 0.65, 0.00, 0.00],
                [0.00, 0.00, 0.83, 0.81],
                [0.00, 0.00, 0.17, 0.19],
            ]
        )
        mat_groom = np.array(
            [
                [0.38, 0.40, 0.00, 0.00],
                [0.62, 0.60, 0.00, 0.00],
                [0.00, 0.00, 0.77, 0.77],
                [0.00, 0.00, 0.23, 0.23],
            ]
        )

        l1_edge_colors = {
            e: (VLPFC_COLOR if e[0] in ("45a", "46v") else PMV_COLOR) for e in l1_edges
        }
        l1_graph = gnn_utils.create_directed_graph(
            vertices=l1_order,
            edges=l1_edges,
            layout=l1_layout,
            weights=mat_forage,
            vertex_config={
                "45a": {"fill_color": VLPFC_COLOR, "radius": 0.36},
                "46v": {"fill_color": VLPFC_COLOR, "radius": 0.36},
                "F5hand": {"fill_color": PMV_COLOR, "radius": 0.36},
                "F5mouth": {"fill_color": PMV_COLOR, "radius": 0.36},
            },
            edge_colors=l1_edge_colors,
            labels={"45a": "45a", "46v": "46v", "F5hand": "F5h", "F5mouth": "F5m"},
            label_font_size=15,
            self_loop_directions={
                "45a": LEFT,
                "46v": RIGHT,
                "F5hand": LEFT,
                "F5mouth": RIGHT,
            },
        )

        heatmap = gnn_utils.create_attention_heatmap(
            mat_forage,
            row_labels=["45a", "46v", "F5h", "F5m"],
            col_labels=["45a", "46v", "F5h", "F5m"],
            cell_size=0.68,
            cmap_colors=("#f8fafc", "#38bdf8", "#1e3a8a"),
            mask_zero=True,
            zero_color="#0f172a",
            block_outlines=[
                (range(0, 2), range(0, 2), VLPFC_COLOR, 3.2),
                (range(2, 4), range(2, 4), PMV_COLOR, 3.2),
            ],
            center=RIGHT * 3.1 + DOWN * 0.35,
        )

        state_badge = Text("Grasping Foraging (Single-Array Dominance)", font_size=17, color=TEXT_DARK)
        state_badge.to_edge(DOWN, buff=0.35)

        self.play(FadeIn(l1_graph), FadeIn(heatmap), FadeIn(state_badge), run_time=0.8)

        # Spotlight receiver column 2 (F5hand) to demonstrate Σ = 1.00 budget
        col_hl = gnn_utils.highlight_heatmap_column(
            self, heatmap, col_idx=2, color="#f59e0b", run_time=0.5
        )
        gnn_utils.pulse_directed_edges(
            self, l1_graph, edges=[("46v", "45a"), ("F5hand", "F5mouth")], run_time=0.8
        )

        # Synchronized transition from Foraging -> Social Grooming
        groom_badge = Text("Grasping Grooming (Balanced Partner Sharing)", font_size=17, color=VLPFC_COLOR)
        groom_badge.to_edge(DOWN, buff=0.35)
        self.play(
            *gnn_utils.update_directed_weights(self, l1_graph, mat_groom, play=False),
            *gnn_utils.update_attention_heatmap(self, heatmap, mat_groom, play=False),
            Transform(state_badge, groom_badge),
            run_time=0.9,
        )
        self.wait(0.45)

        self.play(
            FadeOut(l1_graph),
            FadeOut(heatmap),
            FadeOut(col_hl),
            FadeOut(state_badge),
            run_time=0.5,
        )

        # ------------------------------------------------------------------
        # Stage 3: Level 2 Push-Pull Polarization & Virtual Unilateral Lesion
        # ------------------------------------------------------------------
        sub3 = Text(
            "3. Macro-Scale vlPFC <-> PMv Push-Pull & Virtual Pathway Lesion",
            font_size=19,
            color=TEXT_MUTED,
        ).next_to(title, DOWN, buff=0.14)
        self.play(Transform(subtitle, sub3), run_time=0.4)

        l2_edges = [
            ("vlPFC", "vlPFC"),
            ("PMv", "PMv"),
            ("vlPFC", "PMv"),
            ("PMv", "vlPFC"),
        ]
        l2_layout = {
            "vlPFC": np.array([-2.3, -0.2, 0.0]),
            "PMv": np.array([2.3, -0.2, 0.0]),
        }
        l2_graph = gnn_utils.create_directed_graph(
            vertices=["vlPFC", "PMv"],
            edges=l2_edges,
            layout=l2_layout,
            weights={
                ("vlPFC", "vlPFC"): 0.55,
                ("PMv", "PMv"): 0.55,
                ("vlPFC", "PMv"): 0.45,
                ("PMv", "vlPFC"): 0.45,
            },
            vertex_config={
                "vlPFC": {"fill_color": VLPFC_COLOR, "radius": 0.52},
                "PMv": {"fill_color": PMV_COLOR, "radius": 0.52},
            },
            edge_colors={
                ("vlPFC", "vlPFC"): VLPFC_COLOR,
                ("PMv", "PMv"): PMV_COLOR,
                ("vlPFC", "PMv"): "#dc2626",
                ("PMv", "vlPFC"): "#0284c7",
            },
            labels=True,
            label_font_size=20,
            curve_angle=0.55,
            self_loop_radius=0.46,
            self_loop_directions={"vlPFC": LEFT, "PMv": RIGHT},
        )
        td_label = Text("Top-Down (vlPFC -> PMv)", font_size=16, color="#dc2626").move_to(
            np.array([0.0, 1.05, 0.0])
        )
        bu_label = Text("Bottom-Up (PMv -> vlPFC)", font_size=16, color="#0284c7").move_to(
            np.array([0.0, -1.45, 0.0])
        )

        self.play(FadeIn(l2_graph), FadeIn(td_label), FadeIn(bu_label), run_time=0.7)

        # Push-pull shift: Top-Down surges while Bottom-Up suppresses
        gnn_utils.update_directed_weights(
            self,
            l2_graph,
            {
                ("vlPFC", "vlPFC"): 0.78,
                ("PMv", "PMv"): 0.18,
                ("vlPFC", "PMv"): 0.82,
                ("PMv", "vlPFC"): 0.22,
            },
            run_time=0.75,
        )
        gnn_utils.pulse_directed_edges(
            self, l2_graph, edges=[("vlPFC", "PMv"), ("PMv", "vlPFC")], run_time=0.8
        )

        # In silico Top-Down unilateral lesion (self-loops & Bottom-Up remain intact)
        lesion_note = Text(
            "In Silico Unilateral Lesion: Severing vlPFC -> PMv (Self-Loops Intact)",
            font_size=17,
            color="#dc2626",
        ).to_edge(DOWN, buff=0.35)
        self.play(FadeIn(lesion_note), run_time=0.3)
        gnn_utils.animate_edge_lesion(self, l2_graph, edges=[("vlPFC", "PMv")], run_time=0.7)

        # Pulse both directions: Bottom-Up passes, Top-Down is blocked at the cut!
        gnn_utils.pulse_directed_edges(
            self,
            l2_graph,
            edges=[("vlPFC", "PMv"), ("PMv", "vlPFC")],
            show_blocked=True,
            run_time=0.95,
        )
        self.wait(0.3)

        # Restore lesioned pathway cleanly
        gnn_utils.restore_lesioned_edges(self, l2_graph, run_time=0.6)
        self.wait(0.4)

        self.play(
            FadeOut(title),
            FadeOut(subtitle),
            FadeOut(l2_graph),
            FadeOut(td_label),
            FadeOut(bu_label),
            FadeOut(lesion_note),
            run_time=0.5,
        )


