"""
GNN Animation Utilities Module

This module provides helper functions and mobject wrappers to simplify
constructing graphs, styling vertices/edges, attaching feature vectors or
feature bar charts, visualizing 2D embedding spaces, animating message passing
and attention weights, building Spiking GNN (SGNN) raster plots and membrane
potential gauges, and animating directed/hierarchical attention connectomes,
attention heatmaps, spatial pooling tiers, and virtual pathway lesions in Manim.
"""

from manim import *
import networkx as nx
import numpy as np


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

def _resolve_edge(graph, u, v):
    """Return `(edge_key, edge_mobject)` for undirected lookup, or `(None, None)`."""
    if (u, v) in graph.edges:
        return (u, v), graph.edges[(u, v)]
    if (v, u) in graph.edges:
        return (v, u), graph.edges[(v, u)]
    return None, None


def _oriented_edge_copy(graph, u, v, color, width):
    """Copy an edge mobject and orient its points from vertex `u` toward vertex `v`."""
    _, edge_mob = _resolve_edge(graph, u, v)
    if edge_mob is None:
        return None
    copy_mob = edge_mob.copy().set_stroke(color=color, width=width, opacity=1.0)
    if u in graph.vertices and v in graph.vertices:
        start_pos = graph.vertices[u].get_center()
        dist_start = np.linalg.norm(copy_mob.get_start() - start_pos)
        dist_end = np.linalg.norm(copy_mob.get_end() - start_pos)
        if dist_end < dist_start:
            copy_mob.reverse_points()
    return copy_mob


# ---------------------------------------------------------------------------
# Graph Construction, Styling & Layouts
# ---------------------------------------------------------------------------

def compute_nx_layout(
    vertices,
    edges,
    algorithm="spring",
    scale=2.5,
    center=ORIGIN,
    seed=42,
):
    """Compute a 3D Manim coordinate layout using NetworkX.

    Args:
        vertices (list): List of node identifiers.
        edges (list of tuples): List of `(u, v)` edge tuples.
        algorithm (str, optional): One of `"spring"`, `"kamada_kawai"`,
            `"circular"`, `"shell"`, or `"spectral"`. Defaults to `"spring"`.
        scale (float, optional): Half-extent scaling radius in Manim scene units.
            Defaults to 2.5.
        center (np.ndarray, optional): 3D center offset. Defaults to `ORIGIN`.
        seed (int, optional): Random seed for spring layout reproducibility.
            Defaults to 42.

    Returns:
        dict: Mapping `{node_id: np.array([x, y, 0.0]) + center}`.
    """
    G = nx.Graph()
    G.add_nodes_from(vertices)
    G.add_edges_from(edges)

    if algorithm == "spring":
        pos_2d = nx.spring_layout(G, seed=seed)
    elif algorithm == "kamada_kawai":
        pos_2d = nx.kamada_kawai_layout(G)
    elif algorithm == "circular":
        pos_2d = nx.circular_layout(G)
    elif algorithm == "shell":
        pos_2d = nx.shell_layout(G)
    elif algorithm == "spectral":
        pos_2d = nx.spectral_layout(G)
    else:
        raise ValueError(
            f"Unknown layout algorithm '{algorithm}'. "
            "Choose from: 'spring', 'kamada_kawai', 'circular', 'shell', 'spectral'."
        )

    coords = np.array([pos_2d[v] for v in vertices], dtype=float)
    if len(coords) > 0:
        coords -= coords.mean(axis=0)
        max_extent = np.max(np.abs(coords))
        if max_extent > 1e-8:
            coords = (coords / max_extent) * scale

    center_arr = np.array(center, dtype=float)
    return {
        v: np.array([coords[idx][0], coords[idx][1], 0.0]) + center_arr
        for idx, v in enumerate(vertices)
    }


def create_styled_graph(
    vertices,
    edges,
    layout,
    default_color="#38bdf8",
    default_edge_color="#64748b",
    default_edge_width=3,
    default_radius=0.25,
    vertex_config=None,
    edge_config=None,
):
    """Create and return a styled Manim Graph object.

    Args:
        vertices (list): List of node identifiers (e.g., `[1, 2, 3]`).
        edges (list of tuples): List of edge tuples (e.g., `[(1, 2), (2, 3)]`).
        layout (dict): Mapping of node IDs to 3D numpy coordinate arrays.
        default_color (str, optional): Default fill color for nodes. Defaults to `"#38bdf8"`.
        default_edge_color (str, optional): Default stroke color for edges. Defaults to `"#64748b"`.
        default_edge_width (int, optional): Default stroke width for edges. Defaults to 3.
        default_radius (float, optional): Default radius for nodes. Defaults to 0.25.
        vertex_config (dict, optional): Per-node or global vertex config overrides.
        edge_config (dict, optional): Per-edge or global edge config overrides.

    Returns:
        Graph: Styled Manim Graph mobject.
    """
    final_vertex_config = {
        "fill_color": default_color,
        "radius": default_radius,
        "stroke_color": WHITE,
    }
    if vertex_config:
        final_vertex_config.update(vertex_config)

    if vertex_config:
        for v in vertices:
            if v in vertex_config and isinstance(vertex_config[v], dict):
                base = {
                    "fill_color": default_color,
                    "radius": default_radius,
                    "stroke_color": WHITE,
                }
                base.update(vertex_config[v])
                final_vertex_config[v] = base

    final_edge_config = {
        "stroke_color": default_edge_color,
        "stroke_width": default_edge_width,
    }
    if edge_config:
        final_edge_config.update(edge_config)

    return Graph(
        vertices,
        edges,
        layout=layout,
        vertex_config=final_vertex_config,
        edge_config=final_edge_config,
    )


def create_glowing_node(
    center,
    color="#38bdf8",
    radius=0.25,
    glow_layers=3,
    max_scale=2.1,
    core_stroke_width=1.5,
):
    """Build a layered-opacity glowing halo node for emphasis on dark or light themes.

    Args:
        center (np.ndarray): 3D position of the node center.
        color (str, optional): Base glow and core color. Defaults to `"#38bdf8"`.
        radius (float, optional): Core dot radius. Defaults to 0.25.
        glow_layers (int, optional): Number of translucent halo rings. Defaults to 3.
        max_scale (float, optional): Radius multiplier of outermost glow ring. Defaults to 2.1.
        core_stroke_width (float, optional): Outline stroke width on the core dot. Defaults to 1.5.

    Returns:
        VGroup: Group ordered from outermost halo to solid core.
    """
    layers = VGroup()
    if glow_layers > 0:
        scales = np.linspace(max_scale, 1.25, glow_layers)
        opacities = np.linspace(0.15, 0.42, glow_layers)
        for s, op in zip(scales, opacities):
            halo = Dot(point=center, radius=radius * float(s), color=color)
            halo.set_fill(color=color, opacity=float(op))
            layers.add(halo)

    core = Dot(point=center, radius=radius, color=color)
    if core_stroke_width > 0:
        core.set_stroke(color=WHITE, width=core_stroke_width)
    layers.add(core)
    return layers


def highlight_nodes(scene, graph, node_colors, play=True, run_time=0.6):
    """Update the fill color of multiple nodes.

    Args:
        scene (Scene): The active Manim Scene context.
        graph (Graph): The Manim Graph containing the vertices.
        node_colors (dict): Mapping of `{node_id: color}`.
        play (bool, optional): If True, executes `scene.play` directly. Defaults to True.
        run_time (float, optional): Animation duration. Defaults to 0.6.

    Returns:
        list: List of Animation objects.
    """
    animations = []
    for node_id, color in node_colors.items():
        if node_id in graph.vertices:
            animations.append(graph.vertices[node_id].animate.set_fill_color(color))
    if play and animations:
        scene.play(*animations, run_time=run_time)
    return animations


def highlight_edges(
    scene,
    graph,
    edges_to_highlight,
    color,
    width=5,
    opacity=1.0,
    play=True,
    run_time=0.6,
):
    """Highlight a subset of edges, handling undirected key lookups.

    Args:
        scene (Scene): The active Manim Scene context.
        graph (Graph): The Manim Graph containing the edges.
        edges_to_highlight (list of tuples): List of `(u, v)` edge tuples.
        color (str): Highlight color.
        width (float, optional): Highlight stroke width. Defaults to 5.
        opacity (float, optional): Stroke opacity. Defaults to 1.0.
        play (bool, optional): If True, executes `scene.play` directly. Defaults to True.
        run_time (float, optional): Animation duration. Defaults to 0.6.

    Returns:
        list: List of Animation objects.
    """
    animations = []
    for edge in edges_to_highlight:
        _, edge_mob = _resolve_edge(graph, edge[0], edge[1])
        if edge_mob is not None:
            animations.append(
                edge_mob.animate.set_stroke(color=color, width=width, opacity=opacity)
            )
    if play and animations:
        scene.play(*animations, run_time=run_time)
    return animations


def dim_inactive_subgraph(
    scene,
    graph,
    active_nodes,
    active_edges=None,
    dim_opacity=0.2,
    active_opacity=1.0,
    play=True,
    run_time=0.5,
):
    """Dim non-active vertices and edges to spotlight a local subgraph.

    Args:
        scene (Scene): The active Manim Scene context.
        graph (Graph): The Manim Graph object.
        active_nodes (iterable): Node IDs to keep at `active_opacity`.
        active_edges (iterable of tuples, optional): Edge tuples to keep active.
            If None, keeps edges whose endpoints are both in `active_nodes`.
        dim_opacity (float, optional): Opacity for inactive elements. Defaults to 0.2.
        active_opacity (float, optional): Opacity for active elements. Defaults to 1.0.
        play (bool, optional): If True, executes `scene.play` directly. Defaults to True.
        run_time (float, optional): Animation duration. Defaults to 0.5.

    Returns:
        list: List of Animation objects.
    """
    active_node_set = set(active_nodes)
    active_edge_set = None
    if active_edges is not None:
        active_edge_set = set()
        for u, v in active_edges:
            active_edge_set.add((u, v))
            active_edge_set.add((v, u))

    animations = []
    for v, mob in graph.vertices.items():
        op = active_opacity if v in active_node_set else dim_opacity
        animations.append(mob.animate.set_opacity(op))

    for (u, v), edge_mob in graph.edges.items():
        if active_edge_set is not None:
            is_active = (u, v) in active_edge_set
        else:
            is_active = (u in active_node_set) and (v in active_node_set)
        op = active_opacity if is_active else dim_opacity
        animations.append(edge_mob.animate.set_stroke(opacity=op))

    if play and animations:
        scene.play(*animations, run_time=run_time)
    return animations


def reset_graph_style(
    scene,
    graph,
    node_color="#38bdf8",
    edge_color="#64748b",
    edge_width=3,
    opacity=1.0,
    play=True,
    run_time=0.5,
):
    """Restore all nodes and edges of a graph to a uniform baseline style.

    Args:
        scene (Scene): The active Manim Scene context.
        graph (Graph): The Manim Graph object.
        node_color (str, optional): Uniform node fill color. Defaults to `"#38bdf8"`.
        edge_color (str, optional): Uniform edge stroke color. Defaults to `"#64748b"`.
        edge_width (float, optional): Uniform edge stroke width. Defaults to 3.
        opacity (float, optional): Target opacity for all elements. Defaults to 1.0.
        play (bool, optional): If True, executes `scene.play` directly. Defaults to True.
        run_time (float, optional): Animation duration. Defaults to 0.5.

    Returns:
        list: List of Animation objects.
    """
    animations = []
    for mob in graph.vertices.values():
        animations.append(
            mob.animate.set_fill(color=node_color, opacity=opacity).set_stroke(opacity=opacity)
        )
    for edge_mob in graph.edges.values():
        animations.append(
            edge_mob.animate.set_stroke(color=edge_color, width=edge_width, opacity=opacity)
        )
    if play and animations:
        scene.play(*animations, run_time=run_time)
    return animations


# ---------------------------------------------------------------------------
# Message Passing & Attention Primitives
# ---------------------------------------------------------------------------

def animate_message_passing(
    scene,
    graph,
    target_node,
    neighbors,
    message_color=None,
    run_time=1.5,
):
    """Animate message dots flowing from neighbors to a central target node.

    Args:
        scene (Scene): The active Manim Scene context.
        graph (Graph): The Manim Graph object.
        target_node: Node ID representing the target aggregator.
        neighbors (list): Node IDs representing local neighbors.
        message_color (str, optional): Overriding dot color. Defaults to matching source node colors.
        run_time (float, optional): Animation duration. Defaults to 1.5.
    """
    target_pos = graph.vertices[target_node].get_center()
    dots = []
    animations = []

    for neighbor in neighbors:
        if neighbor in graph.vertices:
            color = message_color or graph.vertices[neighbor].get_fill_color()
            start_pos = graph.vertices[neighbor].get_center()
            dot = Dot(point=start_pos, color=color, radius=0.1)
            dots.append(dot)
            scene.add(dot)
            animations.append(dot.animate.move_to(target_pos))

    if animations:
        scene.play(*animations, run_time=run_time, rate_func=linear)

    for dot in dots:
        scene.remove(dot)


def pulse_edges(
    scene,
    graph,
    edges,
    color=YELLOW,
    width=6,
    time_width=0.35,
    style="both",
    ball_radius=0.085,
    glow_layers=2,
    fade_into_target=True,
    fade_from_source=True,
    play=True,
    run_time=0.8,
):
    """Send directional pulses along `(u, v)` edges as a flash, a glowing ball, or both.

    Each tuple `(u, v)` travels from `u` toward `v`, automatically reversing the
    underlying edge copy if the graph stored the edge as `(v, u)`.

    Args:
        scene (Scene): The active Manim Scene context.
        graph (Graph): The Manim Graph object.
        edges (list of tuples): Directed `(u, v)` edge tuples.
        color (str, optional): Pulse color. Defaults to `YELLOW`.
        width (float, optional): Flash stroke width. Defaults to 6.
        time_width (float, optional): Fractional flash tail length. Defaults to 0.35.
        style (str, optional): Visual pulse mode: `"flash"` (`ShowPassingFlash` only),
            `"ball"` (traveling glowing orb only), or `"both"` (flash + glowing orb).
            Defaults to `"both"`.
        ball_radius (float, optional): Core radius of the traveling glowing orb.
            Defaults to 0.085.
        glow_layers (int, optional): Halo layers around the traveling orb. Defaults to 2.
        fade_into_target (bool, optional): Smoothly fade the orb's opacity to 0 as it
            crosses the receiving node's perimeter toward its center. Defaults to True.
        fade_from_source (bool, optional): Smoothly ramp the orb's opacity from 0 to 1
            as it exits the source node's perimeter. Defaults to True.
        play (bool, optional): If True, executes `scene.play` directly. Defaults to True.
        run_time (float, optional): Animation duration. Defaults to 0.8.

    Returns:
        list: List of Animation objects.
    """
    if style not in ("flash", "ball", "both"):
        raise ValueError(f"Unknown pulse style '{style}'. Choose from: 'flash', 'ball', 'both'.")

    animations = []
    for u, v in edges:
        path = _oriented_edge_copy(graph, u, v, color=color, width=width)
        if path is None:
            continue

        if style in ("flash", "both"):
            animations.append(
                ShowPassingFlash(path.copy(), time_width=time_width, run_time=run_time)
            )

        if style in ("ball", "both"):
            orb = create_glowing_node(
                center=path.get_start(),
                color=color,
                radius=ball_radius,
                glow_layers=glow_layers,
                max_scale=2.2,
                core_stroke_width=0.0,
            )
            # Add a subtle bright specular center so the orb reads clearly on dark or light themes
            highlight = Dot(
                point=path.get_start(),
                radius=ball_radius * 0.42,
                color=WHITE,
                fill_opacity=0.85,
            )
            orb.add(highlight)

            if fade_into_target or fade_from_source:
                src_center = (
                    graph.vertices[u].get_center()
                    if u in graph.vertices
                    else path.get_start()
                )
                src_radius = (
                    max(graph.vertices[u].width / 2.0, 1e-4)
                    if u in graph.vertices
                    else 0.25
                )
                dst_center = (
                    graph.vertices[v].get_center()
                    if v in graph.vertices
                    else path.get_end()
                )
                dst_radius = (
                    max(graph.vertices[v].width / 2.0, 1e-4)
                    if v in graph.vertices
                    else 0.25
                )
                base_opacities = [float(sub.get_fill_opacity()) for sub in orb]

                def _make_orb_updater(
                    _path=path,
                    _src_c=src_center,
                    _src_r=src_radius,
                    _dst_c=dst_center,
                    _dst_r=dst_radius,
                    _base_ops=base_opacities,
                ):
                    def _update_orb(mob, alpha):
                        pos = _path.point_from_proportion(alpha)
                        mob.move_to(pos)

                        op_scale = 1.0
                        if fade_from_source:
                            dist_src = float(np.linalg.norm(pos - _src_c))
                            op_scale = min(op_scale, float(np.clip(dist_src / _src_r, 0.0, 1.0)))
                        if fade_into_target:
                            dist_dst = float(np.linalg.norm(pos - _dst_c))
                            # Fade cleanly from full opacity at the perimeter to 0 well inside the node
                            inner_cutoff = 0.2 * _dst_r
                            t = (dist_dst - inner_cutoff) / max(_dst_r - inner_cutoff, 1e-4)
                            op_scale = min(op_scale, float(np.clip(t, 0.0, 1.0)))

                        for sub, base_op in zip(mob, _base_ops):
                            sub.set_fill(opacity=base_op * op_scale)

                    return _update_orb

                animations.append(
                    UpdateFromAlphaFunc(
                        orb, _make_orb_updater(), run_time=run_time, remover=True
                    )
                )
            else:
                animations.append(
                    MoveAlongPath(orb, path, run_time=run_time, remover=True)
                )

    if play and animations:
        scene.play(*animations, run_time=run_time)
    return animations


def animate_weighted_messages(
    scene,
    graph,
    target_node,
    neighbor_weights,
    color=None,
    show_labels=True,
    label_color=WHITE,
    min_width=1.5,
    max_width=8.0,
    pulse_style="both",
    fade_into_target=True,
    fade_from_source=True,
    run_time=1.2,
):
    """Animate attention-weighted (GAT) edges, badges, and directional message pulses.

    Args:
        scene (Scene): The active Manim Scene context.
        graph (Graph): The Manim Graph object.
        target_node: Target node receiving weighted messages.
        neighbor_weights (dict): Mapping `{neighbor_id: alpha_weight}`.
        color (str, optional): Override pulse/edge color. Defaults to each neighbor's fill color.
        show_labels (bool, optional): Display floating weight badges near each edge. Defaults to True.
        label_color (str, optional): Color of weight badge text. Defaults to `WHITE`.
        min_width (float, optional): Minimum edge stroke width. Defaults to 1.5.
        max_width (float, optional): Maximum edge stroke width. Defaults to 8.0.
        pulse_style (str, optional): Passed to `pulse_edges` (`"flash"`, `"ball"`, or `"both"`).
            Defaults to `"both"`.
        fade_into_target (bool, optional): Fade pulse orbs as they enter the target node.
            Defaults to True.
        fade_from_source (bool, optional): Fade pulse orbs in as they exit source nodes.
            Defaults to True.
        run_time (float, optional): Pulse animation duration. Defaults to 1.2.

    Returns:
        VGroup: Group of created weight badge mobjects (empty if `show_labels=False`).
    """
    if not neighbor_weights:
        return VGroup()

    max_w = max(abs(w) for w in neighbor_weights.values())
    if max_w < 1e-8:
        max_w = 1.0

    edge_anims = []
    pulse_anims = []
    labels = VGroup()
    target_pos = graph.vertices[target_node].get_center()

    for neighbor, weight in neighbor_weights.items():
        if neighbor not in graph.vertices:
            continue
        _, edge_mob = _resolve_edge(graph, neighbor, target_node)
        if edge_mob is None:
            continue

        norm = float(np.clip(abs(weight) / max_w, 0.0, 1.0))
        width = min_width + norm * (max_width - min_width)
        opacity = 0.25 + 0.75 * norm
        edge_color = color or graph.vertices[neighbor].get_fill_color()

        edge_anims.append(
            edge_mob.animate.set_stroke(color=edge_color, width=width, opacity=opacity)
        )

        # Scale traveling orb radius proportionally to the attention weight
        orb_radius = 0.05 + 0.07 * norm
        pulse_anims.extend(
            pulse_edges(
                scene,
                graph,
                [(neighbor, target_node)],
                color=edge_color,
                width=width + 2.0,
                time_width=0.4,
                style=pulse_style,
                ball_radius=orb_radius,
                fade_into_target=fade_into_target,
                fade_from_source=fade_from_source,
                play=False,
                run_time=run_time,
            )
        )

        if show_labels:
            src_pos = graph.vertices[neighbor].get_center()
            midpoint = 0.5 * (src_pos + target_pos)
            edge_vec = target_pos - src_pos
            perp = np.array([-edge_vec[1], edge_vec[0], 0.0])
            perp_norm = np.linalg.norm(perp)
            offset = (perp / perp_norm) * 0.32 if perp_norm > 1e-6 else UP * 0.32

            badge = Text(f"{weight:.2f}", font_size=18, color=label_color)
            badge.move_to(midpoint + offset)
            labels.add(badge)

    if edge_anims or len(labels) > 0:
        first_stage = list(edge_anims)
        if len(labels) > 0:
            first_stage.append(FadeIn(labels))
        scene.play(*first_stage, run_time=0.6)

    if pulse_anims:
        scene.play(*pulse_anims, run_time=run_time)

    return labels


def animate_k_hop_wave(
    scene,
    graph,
    start_node,
    max_hops=2,
    hop_colors=None,
    edge_width=5,
    run_time=0.8,
    wait_time=0.3,
):
    """Highlight expanding K-hop neighborhoods via BFS from `start_node`.

    Args:
        scene (Scene): The active Manim Scene context.
        graph (Graph): The Manim Graph object.
        start_node: Center node ID (hop 0).
        max_hops (int, optional): Maximum BFS depth to animate. Defaults to 2.
        hop_colors (list, optional): List of colors indexed by hop distance.
        edge_width (float, optional): Highlighted edge stroke width. Defaults to 5.
        run_time (float, optional): Duration per hop wave. Defaults to 0.8.
        wait_time (float, optional): Pause after each hop. Defaults to 0.3.

    Returns:
        dict: Mapping `{hop_distance: [node_ids]}`.
    """
    if hop_colors is None:
        hop_colors = ["#ff79c6", "#38bdf8", "#34d399", "#fbbf24", "#c084fc"]

    G = nx.Graph()
    G.add_nodes_from(graph.vertices.keys())
    G.add_edges_from(graph.edges.keys())

    distances = nx.single_source_shortest_path_length(G, start_node, cutoff=max_hops)
    hops = {}
    for node, dist in distances.items():
        hops.setdefault(dist, []).append(node)

    for h in range(max_hops + 1):
        nodes_at_h = hops.get(h, [])
        if not nodes_at_h:
            break
        color = hop_colors[h % len(hop_colors)]

        anims = highlight_nodes(
            scene, graph, {n: color for n in nodes_at_h}, play=False
        )
        if h > 0:
            prev_nodes = set(hops.get(h - 1, []))
            hop_edges = []
            for n in nodes_at_h:
                for nb in G.neighbors(n):
                    if nb in prev_nodes:
                        hop_edges.append((nb, n))
            anims.extend(
                highlight_edges(
                    scene, graph, hop_edges, color=color, width=edge_width, play=False
                )
            )
            anims.extend(
                pulse_edges(
                    scene,
                    graph,
                    hop_edges,
                    color=color,
                    width=edge_width + 2,
                    play=False,
                    run_time=run_time,
                )
            )

        if anims:
            scene.play(*anims, run_time=run_time)
            if wait_time > 0:
                scene.wait(wait_time)

    return hops


# ---------------------------------------------------------------------------
# Feature & Embedding Space Visualization
# ---------------------------------------------------------------------------

def attach_feature_vector(
    scene,
    graph,
    node_id,
    values,
    direction=UP,
    buff=0.2,
    color="#ff79c6",
    play=True,
):
    """Attach a column matrix next to a node representing its feature vector.

    Args:
        scene (Scene): The active Manim Scene context.
        graph (Graph): The Manim Graph object.
        node_id: Node ID to place the vector next to.
        values (list): Numeric vector values.
        direction (np.ndarray, optional): Direction relative to the node. Defaults to `UP`.
        buff (float, optional): Offset buffer distance. Defaults to 0.2.
        color (str, optional): Bracket border color. Defaults to `"#ff79c6"`.
        play (bool, optional): If True, executes `scene.play` directly. Defaults to True.

    Returns:
        Matrix: The created Manim Matrix object.
    """
    matrix_data = [[v] for v in values]
    matrix = Matrix(matrix_data, v_buff=0.35, h_buff=0.3).scale(0.6)
    matrix.next_to(graph.vertices[node_id], direction, buff=buff)
    matrix.get_brackets().set_color(color)

    if play:
        scene.play(FadeIn(matrix, run_time=0.4))
    return matrix


class FeatureBarGroup(VGroup):
    """Compact mini bar-chart mobject storing layout metadata for smooth updates."""

    def __init__(self, baseline, bars, bar_width, bar_spacing, max_height, max_val, bar_colors):
        super().__init__(baseline, *bars)
        self.baseline = baseline
        self.bars = bars
        self.bar_width = bar_width
        self.bar_spacing = bar_spacing
        self.max_height = max_height
        self.max_val = max_val
        self.bar_colors = list(bar_colors)


def _build_feature_bar_group(
    values,
    bar_colors=None,
    max_height=0.55,
    bar_width=0.14,
    bar_spacing=0.05,
    max_val=1.0,
    baseline_color="#94a3b8",
):
    """Construct a `FeatureBarGroup` centered horizontally around `ORIGIN`."""
    default_palette = ["#38bdf8", "#ff79c6", "#34d399", "#fbbf24", "#c084fc"]
    if bar_colors is None:
        colors = [default_palette[i % len(default_palette)] for i in range(len(values))]
    else:
        colors = [bar_colors[i % len(bar_colors)] for i in range(len(values))]

    n = len(values)
    total_width = max(n * bar_width + max(n - 1, 0) * bar_spacing + 0.12, 0.3)
    baseline = Line(
        LEFT * (total_width / 2),
        RIGHT * (total_width / 2),
        color=baseline_color,
        stroke_width=2,
    )

    scale_denom = max(float(max_val), max((abs(v) for v in values), default=1.0), 1e-6)
    bars = []
    start_x = -((n - 1) * (bar_width + bar_spacing)) / 2.0

    for idx, val in enumerate(values):
        frac = float(np.clip(abs(val) / scale_denom, 0.04, 1.0))
        h = frac * max_height
        bar = Rectangle(
            width=bar_width,
            height=h,
            fill_color=colors[idx],
            fill_opacity=0.9,
            stroke_color=WHITE,
            stroke_width=1,
        )
        x_pos = start_x + idx * (bar_width + bar_spacing)
        if val >= 0:
            bar.move_to(np.array([x_pos, h / 2.0, 0.0]))
        else:
            bar.move_to(np.array([x_pos, -h / 2.0, 0.0]))
        bars.append(bar)

    return FeatureBarGroup(
        baseline=baseline,
        bars=bars,
        bar_width=bar_width,
        bar_spacing=bar_spacing,
        max_height=max_height,
        max_val=scale_denom,
        bar_colors=colors,
    )


def attach_feature_bars(
    scene,
    graph,
    node_id,
    values,
    direction=UP,
    bar_colors=None,
    max_height=0.55,
    bar_width=0.14,
    max_val=1.0,
    buff=0.22,
    play=True,
):
    """Attach a compact colored mini bar chart next to a graph node.

    Positive values extend above the baseline; negative values extend below it.

    Args:
        scene (Scene): The active Manim Scene context.
        graph (Graph): The Manim Graph object.
        node_id: Node ID to attach the chart to.
        values (list of float): Feature values to plot.
        direction (np.ndarray, optional): Placement direction relative to the node.
        bar_colors (list, optional): Custom colors per bar.
        max_height (float, optional): Maximum bar height in scene units. Defaults to 0.55.
        bar_width (float, optional): Width of each bar. Defaults to 0.14.
        max_val (float, optional): Reference normalization maximum. Defaults to 1.0.
        buff (float, optional): Offset buffer distance. Defaults to 0.22.
        play (bool, optional): If True, animates `FadeIn`. Defaults to True.

    Returns:
        FeatureBarGroup: The created bar-chart mobject.
    """
    bar_group = _build_feature_bar_group(
        values=values,
        bar_colors=bar_colors,
        max_height=max_height,
        bar_width=bar_width,
        max_val=max_val,
    )
    bar_group.next_to(graph.vertices[node_id], direction, buff=buff)
    if play:
        scene.play(FadeIn(bar_group, run_time=0.4))
    return bar_group


def update_feature_bars(
    scene,
    bar_group,
    new_values,
    bar_colors=None,
    play=True,
    run_time=0.6,
):
    """Smoothly update an existing `FeatureBarGroup` to display new feature values.

    Args:
        scene (Scene): The active Manim Scene context.
        bar_group (FeatureBarGroup): Bar group returned by `attach_feature_bars`.
        new_values (list of float): Updated feature vector values.
        bar_colors (list, optional): Optional replacement bar colors.
        play (bool, optional): If True, executes `scene.play` directly. Defaults to True.
        run_time (float, optional): Animation duration. Defaults to 0.6.

    Returns:
        Animation: The `Transform` animation object.
    """
    target = _build_feature_bar_group(
        values=new_values,
        bar_colors=bar_colors or bar_group.bar_colors,
        max_height=bar_group.max_height,
        bar_width=bar_group.bar_width,
        bar_spacing=bar_group.bar_spacing,
        max_val=bar_group.max_val,
    )
    # Align the new baseline directly onto the existing baseline center
    shift_vec = bar_group.baseline.get_center() - target.baseline.get_center()
    target.shift(shift_vec)

    anim = Transform(bar_group, target, run_time=run_time)
    if play:
        scene.play(anim)
    return anim


class EmbeddingScatter(VGroup):
    """2D latent-space scatter plot paired with graph nodes."""

    def __init__(self, axes, dots, labels, title=None):
        items = [axes, *dots.values(), *labels.values()]
        if title is not None:
            items.append(title)
        super().__init__(*items)
        self.axes = axes
        self.dots = dots
        self.labels = labels
        self.title = title


def create_embedding_scatter(
    embeddings,
    node_colors,
    axes_origin=RIGHT * 3.4,
    size=3.8,
    x_range=(-2.2, 2.2, 1),
    y_range=(-2.2, 2.2, 1),
    axis_color="#64748b",
    dot_radius=0.14,
    show_labels=True,
    label_color=WHITE,
    title_text="Latent Space (2D)",
):
    """Create a 2D embedding scatter plot for visualizing GNN representation learning.

    Args:
        embeddings (dict): Mapping `{node_id: (x, y)}`.
        node_colors (dict): Mapping `{node_id: color}`.
        axes_origin (np.ndarray, optional): Center of the axes. Defaults to `RIGHT * 3.4`.
        size (float, optional): Width and height of the axes. Defaults to 3.8.
        x_range (tuple, optional): `(min, max, step)` for x-axis.
        y_range (tuple, optional): `(min, max, step)` for y-axis.
        axis_color (str, optional): Axis line color. Defaults to `"#64748b"`.
        dot_radius (float, optional): Radius of each embedding dot. Defaults to 0.14.
        show_labels (bool, optional): Draw node ID labels on dots. Defaults to True.
        label_color (str, optional): Label text color. Defaults to `WHITE`.
        title_text (str, optional): Optional label above the axes.

    Returns:
        EmbeddingScatter: A `VGroup` subclass exposing `.axes`, `.dots`, and `.labels`.
    """
    axes = Axes(
        x_range=list(x_range),
        y_range=list(y_range),
        x_length=size,
        y_length=size,
        axis_config={"color": axis_color, "include_tip": True, "tip_length": 0.15},
    )
    axes.move_to(axes_origin)

    dots = {}
    labels = {}
    for node_id, (x, y) in embeddings.items():
        pt = axes.c2p(float(x), float(y))
        dot_color = node_colors.get(node_id, "#38bdf8")
        dot = Dot(point=pt, radius=dot_radius, color=dot_color)
        dot.set_stroke(color=WHITE, width=1.2)
        dots[node_id] = dot

        if show_labels:
            lbl = Text(str(node_id), font_size=14, color=label_color)
            lbl.next_to(dot, UR, buff=0.05)
            labels[node_id] = lbl

    title = None
    if title_text:
        title = Text(title_text, font_size=20, color=axis_color).next_to(axes, UP, buff=0.2)

    return EmbeddingScatter(axes=axes, dots=dots, labels=labels, title=title)


def update_embedding_scatter(
    scene,
    scatter,
    new_embeddings,
    play=True,
    run_time=1.0,
):
    """Smoothly move embedding dots (and labels) to updated 2D coordinates.

    Args:
        scene (Scene): The active Manim Scene context.
        scatter (EmbeddingScatter): Scatter plot returned by `create_embedding_scatter`.
        new_embeddings (dict): Mapping `{node_id: (x, y)}`.
        play (bool, optional): If True, executes `scene.play` directly. Defaults to True.
        run_time (float, optional): Animation duration. Defaults to 1.0.

    Returns:
        list: List of Animation objects.
    """
    animations = []
    for node_id, (x, y) in new_embeddings.items():
        if node_id not in scatter.dots:
            continue
        new_pt = scatter.axes.c2p(float(x), float(y))
        dot = scatter.dots[node_id]
        shift_vec = new_pt - dot.get_center()
        animations.append(dot.animate.move_to(new_pt))
        if node_id in scatter.labels:
            animations.append(scatter.labels[node_id].animate.shift(shift_vec))

    if play and animations:
        scene.play(*animations, run_time=run_time)
    return animations


# ---------------------------------------------------------------------------
# Spiking GNN (SGNN) & Temporal Primitives
# ---------------------------------------------------------------------------

class RasterPlot(VGroup):
    """Multi-neuron parallel spike-train raster plot container."""

    def __init__(self, rows, lines, labels):
        super().__init__(*rows)
        self.lines = lines
        self.labels = labels

    def n2p(self, node_id, t):
        """Map time `t` on `node_id`'s timeline to 3D Manim scene coordinates."""
        return self.lines[node_id].n2p(t)


def create_raster_plot(
    num_nodes,
    x_range=(0, 10, 1),
    length=5.5,
    origin=RIGHT * 3.2,
    spacing=0.9,
    color="#475569",
    label_prefix="N",
    stroke_width=2,
):
    """Create a multi-row spike-train raster plot for Spiking GNN scenes.

    Args:
        num_nodes (int): Number of neuron timelines (1-indexed: `1..num_nodes`).
        x_range (tuple, optional): `(start, end, step)` for each timeline.
        length (float, optional): Timeline width in scene units. Defaults to 5.5.
        origin (np.ndarray, optional): Center position of the raster stack.
        spacing (float, optional): Vertical distance between timelines. Defaults to 0.9.
        color (str, optional): Timeline and label color. Defaults to `"#475569"`.
        label_prefix (str, optional): Prefix for row labels (e.g., `"N"` -> `"N1"`).
        stroke_width (float, optional): Timeline stroke width. Defaults to 2.

    Returns:
        RasterPlot: A `VGroup` subclass exposing `.lines`, `.labels`, and `.n2p(node_id, t)`.
    """
    rows = []
    lines = {}
    labels = {}
    top_offset = ((num_nodes - 1) / 2.0) * spacing

    for i in range(1, num_nodes + 1):
        line = NumberLine(
            x_range=list(x_range),
            length=length,
            color=color,
            include_numbers=(i == num_nodes),
            stroke_width=stroke_width,
        )
        y_pos = top_offset - (i - 1) * spacing
        line.move_to(np.array(origin, dtype=float) + UP * y_pos)

        if i == num_nodes and hasattr(line, "numbers"):
            line.numbers.set_color(color)

        label = Text(f"{label_prefix}{i}", font_size=16, color=color).next_to(
            line, LEFT, buff=0.2
        )
        # Keep row label centered vertically on the timeline axis even when numbers are shown
        label.set_y(line.n2p(x_range[0])[1])
        lines[i] = line
        labels[i] = label
        rows.append(VGroup(line, label))

    return RasterPlot(rows=rows, lines=lines, labels=labels)


def animate_spike_event(
    scene,
    graph,
    active_nodes,
    spike_color=YELLOW_E,
    resting_color="#1e3a8a",
    raster_plot=None,
    t=None,
    tick_color="#ef4444",
    tick_height=0.5,
    propagate_edges=False,
    pulse_color=None,
    pulse_style="both",
    ball_radius=0.085,
    fade_into_target=True,
    fade_from_source=True,
    flash_radius=0.3,
    run_time=0.25,
    revert_time=0.12,
):
    """Trigger synchronized spike flashes, optional raster ticks, and outgoing edge pulses.

    Args:
        scene (Scene): The active Manim Scene context.
        graph (Graph): The Manim Graph object.
        active_nodes (list): Node IDs firing at this timestep.
        spike_color (str, optional): Active firing node color. Defaults to `YELLOW_E`.
        resting_color (str, optional): Resting node color restored after firing.
        raster_plot (RasterPlot, optional): Raster plot to draw spike ticks on.
        t (float, optional): Timestamp on `raster_plot` for drawing spike ticks.
        tick_color (str, optional): Spike tick line color. Defaults to `"#ef4444"`.
        tick_height (float, optional): Spike tick height. Defaults to 0.5.
        propagate_edges (bool, optional): If True, pulse outgoing edges from spiking nodes.
        pulse_color (str, optional): Outgoing synaptic pulse color. Defaults to `spike_color`.
        pulse_style (str, optional): Pulse style passed to `pulse_edges` (`"flash"`, `"ball"`,
            or `"both"`). Defaults to `"both"`.
        ball_radius (float, optional): Core radius of outgoing pulse orbs. Defaults to 0.085.
        fade_into_target (bool, optional): Fade pulse orbs as they enter receiving nodes.
            Defaults to True.
        fade_from_source (bool, optional): Fade pulse orbs in as they exit firing nodes.
            Defaults to True.
        flash_radius (float, optional): Flash effect radius. Defaults to 0.3.
        run_time (float, optional): Spike activation animation duration. Defaults to 0.25.
        revert_time (float, optional): Duration to revert nodes to resting color. Defaults to 0.12.

    Returns:
        VGroup: Group of created raster tick `Line` mobjects.
    """
    active_spikes = VGroup()
    anims = []
    outgoing_edges = []

    for n in active_nodes:
        if n not in graph.vertices:
            continue

        if raster_plot is not None and t is not None and n in raster_plot.lines:
            base_pt = raster_plot.n2p(n, t)
            tick = Line(
                base_pt,
                base_pt + UP * tick_height,
                color=tick_color,
                stroke_width=4,
            )
            active_spikes.add(tick)

        anims.append(
            Flash(
                graph.vertices[n],
                color=spike_color,
                flash_radius=flash_radius,
                num_lines=7,
                line_length=0.35,
                run_time=max(run_time, 0.25),
                rate_func=smooth,
            )
        )
        anims.append(
            graph.vertices[n].animate(rate_func=rush_from).set_fill_color(spike_color)
        )

        if propagate_edges:
            for u, v in graph.edges.keys():
                if u == n:
                    outgoing_edges.append((n, v))
                elif v == n:
                    outgoing_edges.append((n, u))

    if len(active_spikes) > 0:
        anims.insert(0, Create(active_spikes))

    if outgoing_edges:
        anims.extend(
            pulse_edges(
                scene,
                graph,
                outgoing_edges,
                color=pulse_color or spike_color,
                width=5,
                time_width=0.4,
                style=pulse_style,
                ball_radius=ball_radius,
                fade_into_target=fade_into_target,
                fade_from_source=fade_from_source,
                play=False,
                run_time=max(run_time * 2.0, 0.45),
            )
        )

    if anims:
        scene.play(*anims, run_time=max(run_time * 2.0, 0.45) if outgoing_edges else run_time)

    # Construct revert animations AFTER the active transition completes
    revert_anims = [
        graph.vertices[n].animate.set_fill_color(resting_color)
        for n in active_nodes
        if n in graph.vertices
    ]
    if revert_anims:
        scene.play(*revert_anims, run_time=revert_time)

    return active_spikes


class MembraneGauge(VGroup):
    """Circular membrane-potential gauge wrapping a graph vertex."""

    def __init__(self, bg_ring, arc, node_mob, radius, color, stroke_width):
        super().__init__(bg_ring, arc)
        self.bg_ring = bg_ring
        self.arc = arc
        self.node_mob = node_mob
        self.radius = radius
        self.base_color = color
        self.current_color = color
        self.stroke_width = stroke_width
        self.level = 0.0
        self.frac = 0.0


def _build_membrane_arc(center, radius, frac, color, stroke_width):
    """Create a clockwise progress `Arc` starting at 12 o'clock (`PI / 2`)."""
    clamped = float(np.clip(frac, 0.0, 1.0))
    angle = -max(clamped, 0.002) * TAU
    arc = Arc(
        radius=radius,
        start_angle=PI / 2,
        angle=angle,
        color=color,
        stroke_width=stroke_width,
    )
    arc.move_arc_center_to(center)
    arc.set_stroke(opacity=0.0 if clamped <= 0.002 else 1.0)
    return arc


def _animate_membrane_arc(scene, gauge, start_frac, end_frac, start_color, end_color, run_time):
    """Sweep `gauge.arc` smoothly along its circular perimeter without chord distortion."""
    center = gauge.node_mob.get_center()
    c0 = ManimColor(start_color)
    c1 = ManimColor(end_color)

    def _update(mob, alpha):
        cur_frac = start_frac + (end_frac - start_frac) * alpha
        cur_color = interpolate_color(c0, c1, alpha)
        mob.become(
            _build_membrane_arc(
                center=center,
                radius=gauge.radius,
                frac=cur_frac,
                color=cur_color,
                stroke_width=gauge.stroke_width,
            )
        )

    scene.play(UpdateFromAlphaFunc(gauge.arc, _update), run_time=run_time)
    gauge.frac = float(np.clip(end_frac, 0.0, 1.0))
    gauge.current_color = end_color


def attach_membrane_gauge(
    graph,
    node_id,
    radius_offset=0.14,
    color="#38bdf8",
    bg_color="#334155",
    stroke_width=5,
):
    """Create a circular membrane potential gauge (`V_m`) around a node.

    Args:
        graph (Graph): The Manim Graph object.
        node_id: Node ID to wrap with a gauge.
        radius_offset (float, optional): Extra radial clearance outside the node.
        color (str, optional): Active charge arc color. Defaults to `"#38bdf8"`.
        bg_color (str, optional): Background track ring color. Defaults to `"#334155"`.
        stroke_width (float, optional): Ring stroke width. Defaults to 5.

    Returns:
        MembraneGauge: A `VGroup` subclass tracking the node's membrane potential.
    """
    node_mob = graph.vertices[node_id]
    center = node_mob.get_center()
    node_radius = max(node_mob.width / 2.0, 0.2)
    gauge_radius = node_radius + radius_offset

    bg_ring = Circle(
        radius=gauge_radius,
        color=bg_color,
        stroke_width=stroke_width,
        stroke_opacity=0.35,
    ).move_to(center)

    arc = _build_membrane_arc(
        center=center,
        radius=gauge_radius,
        frac=0.0,
        color=color,
        stroke_width=stroke_width,
    )
    return MembraneGauge(
        bg_ring=bg_ring,
        arc=arc,
        node_mob=node_mob,
        radius=gauge_radius,
        color=color,
        stroke_width=stroke_width,
    )


def update_membrane_potential(
    scene,
    gauge,
    level,
    threshold=1.0,
    fire_color=YELLOW_E,
    reset_level=0.0,
    run_time=0.4,
):
    """Animate membrane potential charging, leaking, or crossing threshold to fire.

    Sweeps strictly along the circular ring perimeter around the node at every
    animation frame (avoiding linear Bézier chord distortion).

    Args:
        scene (Scene): The active Manim Scene context.
        gauge (MembraneGauge): Gauge returned by `attach_membrane_gauge`.
        level (float): New membrane potential level (e.g., `0.4`, `0.75`, `1.0`).
        threshold (float, optional): Firing threshold `V_th`. Defaults to 1.0.
        fire_color (str, optional): Flash and ring color upon firing. Defaults to `YELLOW_E`.
        reset_level (float, optional): Potential level after firing reset. Defaults to 0.0.
        run_time (float, optional): Charge/leak transition duration. Defaults to 0.4.

    Returns:
        bool: `True` if `level >= threshold` (spike fired), else `False`.
    """
    fired = level >= threshold
    denom = max(threshold, 1e-6)
    target_frac = float(np.clip(max(level, 0.0) / denom, 0.0, 1.0))
    target_color = fire_color if fired else gauge.base_color

    _animate_membrane_arc(
        scene=scene,
        gauge=gauge,
        start_frac=gauge.frac,
        end_frac=target_frac,
        start_color=gauge.current_color,
        end_color=target_color,
        run_time=run_time,
    )
    gauge.level = float(level)

    if fired:
        scene.play(
            Flash(
                gauge.node_mob,
                color=fire_color,
                flash_radius=gauge.radius + 0.2,
                num_lines=8,
                line_length=0.3,
                run_time=0.35,
            )
        )
        reset_frac = float(np.clip(max(reset_level, 0.0) / denom, 0.0, 1.0))
        _animate_membrane_arc(
            scene=scene,
            gauge=gauge,
            start_frac=gauge.frac,
            end_frac=reset_frac,
            start_color=gauge.current_color,
            end_color=gauge.base_color,
            run_time=0.3,
        )
        gauge.level = float(reset_level)

    return fired


# ---------------------------------------------------------------------------
# Color & Weight Mapping Helpers
# ---------------------------------------------------------------------------

def _sample_colormap(
    value,
    vmin=0.0,
    vmax=1.0,
    cmap_colors=("#f8fafc", "#38bdf8", "#1e3a8a"),
):
    """Interpolate a scalar `value` through an ordered list of Manim colors."""
    colors = [ManimColor(c) for c in cmap_colors]
    if len(colors) == 0:
        return ManimColor(WHITE)
    if len(colors) == 1:
        return colors[0]

    denom = max(float(vmax) - float(vmin), 1e-8)
    t = float(np.clip((float(value) - float(vmin)) / denom, 0.0, 1.0))
    scaled = t * (len(colors) - 1)
    idx = min(int(np.floor(scaled)), len(colors) - 2)
    local_t = scaled - idx
    return interpolate_color(colors[idx], colors[idx + 1], local_t)


def _contrast_text_color(bg_color, dark="#0f172a", light=WHITE):
    """Pick dark or light text color based on perceived luminance of `bg_color`."""
    rgb = ManimColor(bg_color).to_rgb()
    luminance = 0.299 * float(rgb[0]) + 0.587 * float(rgb[1]) + 0.114 * float(rgb[2])
    return dark if luminance > 0.55 else light


def _weight_to_style(weight, min_width=1.5, max_width=7.5, min_opacity=0.22, max_opacity=1.0):
    """Map a normalized attention weight in `[0, 1]` to `(stroke_width, opacity)`."""
    norm = float(np.clip(abs(float(weight)), 0.0, 1.0))
    width = float(min_width) + norm * (float(max_width) - float(min_width))
    opacity = float(min_opacity) + norm * (float(max_opacity) - float(min_opacity))
    return width, opacity


def _normalize_directed_weights(weights, vertex_order, edges):
    """Convert a dict `{(u, v): w}` or 2D adjacency matrix `A[sender_i, receiver_j]` to a dict."""
    if weights is None:
        return {e: 0.5 for e in edges}
    if isinstance(weights, dict):
        return {e: float(weights.get(e, 0.0)) for e in edges}

    mat = np.asarray(weights, dtype=float)
    idx_map = {v: idx for idx, v in enumerate(vertex_order)}
    resolved = {}
    for u, v in edges:
        if u in idx_map and v in idx_map:
            resolved[(u, v)] = float(mat[idx_map[u], idx_map[v]])
        else:
            resolved[(u, v)] = 0.0
    return resolved


# ---------------------------------------------------------------------------
# Directed & Bidirectional Attention Graphs (H-GNN / Connectomes)
# ---------------------------------------------------------------------------

def _build_directed_edge(
    start_center,
    end_center,
    start_radius,
    end_radius,
    is_self_loop=False,
    curve_angle=0.0,
    edge_buff=0.06,
    color="#64748b",
    stroke_width=3.0,
    stroke_opacity=0.85,
    tip_length=0.16,
    self_loop_radius=0.32,
    self_loop_direction=UP,
):
    """Construct `(arrow_mobject, tip_free_path)` for a directed edge or self-loop."""
    start_c = np.array(start_center, dtype=float)
    end_c = np.array(end_center, dtype=float)

    if is_self_loop:
        loop_dir = np.array(self_loop_direction, dtype=float)
        dir_norm = float(np.linalg.norm(loop_dir))
        loop_dir = loop_dir / dir_norm if dir_norm > 1e-6 else np.array(UP, dtype=float)

        base_ang = float(np.arctan2(loop_dir[1], loop_dir[0]))
        loop_center = start_c + loop_dir * (start_radius + self_loop_radius * 0.68)
        gap_half = 0.62
        start_ang = base_ang + PI - gap_half
        sweep_ang = -(TAU - 2.0 * gap_half)

        path = Arc(
            radius=self_loop_radius,
            start_angle=start_ang,
            angle=sweep_ang,
            arc_center=loop_center,
            color=color,
            stroke_width=stroke_width,
            stroke_opacity=stroke_opacity,
        )
    else:
        delta = end_c - start_c
        dist = float(np.linalg.norm(delta))
        if dist < 1e-6:
            u_hat = np.array(RIGHT, dtype=float)
        else:
            u_hat = delta / dist

        if abs(curve_angle) < 1e-4:
            p_start = start_c + u_hat * (start_radius + edge_buff)
            p_end = end_c - u_hat * (end_radius + edge_buff)
            path = Line(
                p_start,
                p_end,
                color=color,
                stroke_width=stroke_width,
                stroke_opacity=stroke_opacity,
            )
        else:
            # Rotate radial offsets so curved arcs leave and arrive cleanly at node borders
            p_start = start_c + rotate_vector(u_hat, -curve_angle / 2.0) * (
                start_radius + edge_buff
            )
            p_end = end_c + rotate_vector(-u_hat, curve_angle / 2.0) * (
                end_radius + edge_buff
            )
            path = ArcBetweenPoints(
                p_start,
                p_end,
                angle=curve_angle,
                color=color,
                stroke_width=stroke_width,
                stroke_opacity=stroke_opacity,
            )

    clean_path = path.copy()
    arrow = path.copy()
    arrow.set_stroke(color=color, width=stroke_width, opacity=stroke_opacity)
    arrow.add_tip(tip_length=tip_length, tip_width=tip_length * 0.78)
    for tip in arrow.get_tips():
        tip.set_fill(color=color, opacity=stroke_opacity)
        tip.set_stroke(color=color, width=0.0, opacity=stroke_opacity)

    return arrow, clean_path


def _animate_directed_edge_style(edge_mob, color, width, opacity):
    """Return animation list updating both curve stroke and arrowhead tip fill/opacity."""
    anims = [edge_mob.animate.set_stroke(color=color, width=width, opacity=opacity)]
    for tip in edge_mob.get_tips():
        anims.append(
            tip.animate.set_fill(color=color, opacity=opacity).set_stroke(
                color=color, width=0.0, opacity=opacity
            )
        )
    return anims


class DirectedAttentionGraph(VGroup):
    """Directed graph container supporting asymmetric curved edges, self-loops, and lesions.

    Follows the adjacency convention `A[i, j]` where row `i` is the sender node
    and column `j` is the receiver node.
    """

    def __init__(
        self,
        vertex_order,
        vertices,
        vertex_labels,
        vertex_radii,
        edges,
        edge_paths,
        weights,
        edge_base_colors,
        edge_style_params,
    ):
        items = list(edges.values()) + list(vertices.values()) + list(vertex_labels.values())
        super().__init__(*items)
        self.vertex_order = list(vertex_order)
        self.vertices = vertices
        self.vertex_labels = vertex_labels
        self.vertex_radii = vertex_radii
        self.edges = edges
        self.edge_paths = edge_paths
        self.weights = dict(weights)
        self.edge_base_colors = dict(edge_base_colors)
        self.edge_style_params = dict(edge_style_params)
        self.lesioned_edges = set()
        self.lesion_markers = {}
        self.lesion_remnants = {}
        self.pre_lesion_styles = {}


def create_directed_graph(
    vertices,
    edges,
    layout,
    weights=None,
    default_color="#38bdf8",
    default_edge_color="#64748b",
    default_radius=0.28,
    vertex_stroke_color=WHITE,
    vertex_stroke_width=2.0,
    vertex_config=None,
    edge_colors=None,
    labels=None,
    label_color=WHITE,
    label_font_size=18,
    curve_angle=0.42,
    edge_buff=0.06,
    tip_length=0.16,
    min_width=1.5,
    max_width=7.5,
    min_opacity=0.22,
    max_opacity=1.0,
    self_loop_radius=0.32,
    self_loop_directions=None,
):
    """Create a directed graph with curved bidirectional arrows, optional self-loops, and weights.

    Opposing edge pairs `(u, v)` and `(v, u)` are automatically curved apart so
    top-down vs. bottom-up or reciprocal pathways remain visually distinct.

    Args:
        vertices (list): Ordered list of node identifiers.
        edges (list of tuples): Directed `(sender, receiver)` tuples, including `(u, u)` self-loops.
        layout (dict): Mapping `{node_id: np.ndarray([x, y, 0.0])}`.
        weights (dict or np.ndarray, optional): Mapping `{(u, v): weight}` or 2D matrix
            `A[sender_i, receiver_j]` indexed by `vertices`. Defaults to uniform `0.5`.
        default_color (str, optional): Default node fill color. Defaults to `"#38bdf8"`.
        default_edge_color (str, optional): Default arrow color. Defaults to `"#64748b"`.
        default_radius (float, optional): Default node radius. Defaults to 0.28.
        vertex_stroke_color (str, optional): Node border stroke color. Defaults to `WHITE`.
        vertex_stroke_width (float, optional): Node border stroke width. Defaults to 2.0.
        vertex_config (dict, optional): Per-node overrides `{v: {"fill_color": ..., "radius": ...}}`.
        edge_colors (dict, optional): Per-edge color overrides `{(u, v): color}`.
        labels (dict or bool, optional): If `True`, label nodes with `str(v)`; if `dict`,
            map `{v: label_text}`; if `None`/`False`, no labels.
        label_color (str, optional): Node label text color. Defaults to `WHITE`.
        label_font_size (int, optional): Node label font size. Defaults to 18.
        curve_angle (float, optional): Arc bend angle (radians) for bidirectional edge pairs.
            Defaults to 0.42.
        edge_buff (float, optional): Clearance between node perimeter and arrow endpoints.
        tip_length (float, optional): Arrowhead length. Defaults to 0.16.
        min_width (float, optional): Stroke width at weight `0.0`. Defaults to 1.5.
        max_width (float, optional): Stroke width at weight `1.0`. Defaults to 7.5.
        min_opacity (float, optional): Opacity at weight `0.0`. Defaults to 0.22.
        max_opacity (float, optional): Opacity at weight `1.0`. Defaults to 1.0.
        self_loop_radius (float, optional): Radius of self-loop arcs. Defaults to 0.32.
        self_loop_directions (dict, optional): Per-node unit vectors `{v: UP/DOWN/LEFT/RIGHT}`
            controlling self-loop orientation. Defaults to pointing radially away from centroid.

    Returns:
        DirectedAttentionGraph: VGroup exposing `.vertices`, `.edges`, `.edge_paths`, `.weights`.
    """
    edge_list = list(edges)
    edge_set = set(edge_list)
    resolved_weights = _normalize_directed_weights(weights, vertices, edge_list)
    edge_colors_map = edge_colors or {}
    v_cfg = vertex_config or {}
    loop_dirs = self_loop_directions or {}

    coords = np.array([layout[v] for v in vertices], dtype=float)
    centroid = coords.mean(axis=0) if len(coords) > 0 else np.zeros(3)

    vertex_mobs = {}
    vertex_labels = {}
    vertex_radii = {}

    for v in vertices:
        cfg = v_cfg.get(v, {}) if isinstance(v_cfg.get(v), dict) else {}
        fill_color = cfg.get("fill_color", default_color)
        radius = float(cfg.get("radius", default_radius))
        stroke_col = cfg.get("stroke_color", vertex_stroke_color)
        stroke_w = float(cfg.get("stroke_width", vertex_stroke_width))

        dot = Dot(point=layout[v], radius=radius, color=fill_color)
        dot.set_fill(color=fill_color, opacity=1.0)
        if stroke_w > 0:
            dot.set_stroke(color=stroke_col, width=stroke_w)
        vertex_mobs[v] = dot
        vertex_radii[v] = radius

        lbl_text = None
        if labels is True:
            lbl_text = str(v)
        elif isinstance(labels, dict) and v in labels:
            lbl_text = str(labels[v])

        if lbl_text is not None:
            lbl = Text(lbl_text, font_size=label_font_size, color=label_color)
            lbl.move_to(layout[v])
            vertex_labels[v] = lbl

    edge_mobs = {}
    edge_paths = {}
    edge_base_colors = {}

    for u, v in edge_list:
        if u not in layout or v not in layout:
            continue
        is_self = u == v
        has_reverse = (not is_self) and ((v, u) in edge_set)
        ang = -abs(float(curve_angle)) if has_reverse else 0.0

        w = resolved_weights.get((u, v), 0.5)
        width, opacity = _weight_to_style(
            w,
            min_width=min_width,
            max_width=max_width,
            min_opacity=min_opacity,
            max_opacity=max_opacity,
        )
        col = edge_colors_map.get((u, v), default_edge_color)
        edge_base_colors[(u, v)] = col

        if is_self:
            if u in loop_dirs:
                ldir = loop_dirs[u]
            else:
                radial = np.array(layout[u], dtype=float) - centroid
                ldir = radial if float(np.linalg.norm(radial)) > 1e-4 else UP
        else:
            ldir = UP

        arrow, clean_path = _build_directed_edge(
            start_center=layout[u],
            end_center=layout[v],
            start_radius=vertex_radii[u],
            end_radius=vertex_radii[v],
            is_self_loop=is_self,
            curve_angle=ang,
            edge_buff=edge_buff,
            color=col,
            stroke_width=width,
            stroke_opacity=opacity,
            tip_length=tip_length,
            self_loop_radius=self_loop_radius,
            self_loop_direction=ldir,
        )
        edge_mobs[(u, v)] = arrow
        edge_paths[(u, v)] = clean_path

    return DirectedAttentionGraph(
        vertex_order=vertices,
        vertices=vertex_mobs,
        vertex_labels=vertex_labels,
        vertex_radii=vertex_radii,
        edges=edge_mobs,
        edge_paths=edge_paths,
        weights=resolved_weights,
        edge_base_colors=edge_base_colors,
        edge_style_params={
            "min_width": min_width,
            "max_width": max_width,
            "min_opacity": min_opacity,
            "max_opacity": max_opacity,
        },
    )


def update_directed_weights(
    scene,
    dir_graph,
    new_weights,
    min_width=None,
    max_width=None,
    min_opacity=None,
    max_opacity=None,
    edge_colors=None,
    play=True,
    run_time=0.8,
):
    """Smoothly update directed edge widths, opacities, and colors from new attention weights.

    Args:
        scene (Scene): The active Manim Scene context.
        dir_graph (DirectedAttentionGraph): Graph returned by `create_directed_graph`.
        new_weights (dict or np.ndarray): Mapping `{(u, v): weight}` or 2D adjacency matrix
            `A[sender_i, receiver_j]`.
        min_width (float, optional): Override minimum stroke width.
        max_width (float, optional): Override maximum stroke width.
        min_opacity (float, optional): Override minimum opacity.
        max_opacity (float, optional): Override maximum opacity.
        edge_colors (dict, optional): Optional per-edge color overrides `{(u, v): color}`.
        play (bool, optional): If True, executes `scene.play` directly. Defaults to True.
        run_time (float, optional): Transition duration. Defaults to 0.8.

    Returns:
        list: List of Animation objects.
    """
    params = dir_graph.edge_style_params
    mw = params["min_width"] if min_width is None else min_width
    xw = params["max_width"] if max_width is None else max_width
    mo = params["min_opacity"] if min_opacity is None else min_opacity
    xo = params["max_opacity"] if max_opacity is None else max_opacity

    edges_to_update = (
        list(new_weights.keys()) if isinstance(new_weights, dict) else list(dir_graph.edges.keys())
    )
    resolved = _normalize_directed_weights(new_weights, dir_graph.vertex_order, edges_to_update)
    color_overrides = edge_colors or {}

    animations = []
    for edge_key, w in resolved.items():
        if edge_key not in dir_graph.edges:
            continue
        dir_graph.weights[edge_key] = w
        if edge_key in dir_graph.lesioned_edges:
            continue

        width, opacity = _weight_to_style(
            w, min_width=mw, max_width=xw, min_opacity=mo, max_opacity=xo
        )
        col = color_overrides.get(edge_key, dir_graph.edge_base_colors.get(edge_key, "#64748b"))
        dir_graph.edge_base_colors[edge_key] = col
        animations.extend(
            _animate_directed_edge_style(dir_graph.edges[edge_key], col, width, opacity)
        )

    if play and animations:
        scene.play(*animations, run_time=run_time)
    return animations


def pulse_directed_edges(
    scene,
    dir_graph,
    edges=None,
    color=None,
    weights=None,
    style="both",
    ball_radius=0.075,
    glow_layers=2,
    time_width=0.35,
    show_blocked=True,
    blocked_color="#ef4444",
    play=True,
    run_time=0.85,
):
    """Send directional pulses along curved edges (and optionally show blocked pulses on lesioned edges).

    Args:
        scene (Scene): The active Manim Scene context.
        dir_graph (DirectedAttentionGraph): Directed graph mobject.
        edges (list of tuples, optional): Directed `(u, v)` edges to pulse. Defaults to all edges.
        color (str, optional): Override pulse color. Defaults to each edge's base color.
        weights (dict, optional): Optional weights scaling orb size and flash width.
            Defaults to `dir_graph.weights`.
        style (str, optional): `"flash"`, `"ball"`, or `"both"`. Defaults to `"both"`.
        ball_radius (float, optional): Base radius of traveling orbs. Defaults to 0.075.
        glow_layers (int, optional): Halo rings around orbs. Defaults to 2.
        time_width (float, optional): Tail fraction for `ShowPassingFlash`. Defaults to 0.35.
        show_blocked (bool, optional): If True, pulses on lesioned edges travel halfway and
            dissipate at the surgical cut mark. If False, lesioned edges are skipped.
        blocked_color (str, optional): Color used when a pulse hits a lesion cut. Defaults to `"#ef4444"`.
        play (bool, optional): If True, executes `scene.play` directly. Defaults to True.
        run_time (float, optional): Pulse duration. Defaults to 0.85.

    Returns:
        list: List of Animation objects.
    """
    if style not in ("flash", "ball", "both"):
        raise ValueError(f"Unknown pulse style '{style}'. Choose from: 'flash', 'ball', 'both'.")

    target_edges = list(dir_graph.edges.keys()) if edges is None else list(edges)
    weight_lookup = weights if isinstance(weights, dict) else dir_graph.weights
    animations = []

    for edge_key in target_edges:
        if edge_key not in dir_graph.edge_paths:
            continue
        path = dir_graph.edge_paths[edge_key]
        w = float(np.clip(abs(weight_lookup.get(edge_key, 0.5)), 0.05, 1.0))
        pulse_col = color or dir_graph.edge_base_colors.get(edge_key, YELLOW)
        flash_w = 2.5 + 5.0 * w
        orb_r = ball_radius * (0.65 + 0.75 * w)

        if edge_key in dir_graph.lesioned_edges:
            if not show_blocked:
                continue
            blocked_orb = create_glowing_node(
                center=path.point_from_proportion(0.0),
                color=pulse_col,
                radius=orb_r,
                glow_layers=glow_layers,
                max_scale=2.0,
                core_stroke_width=0.0,
            )
            base_ops = [float(sub.get_fill_opacity()) for sub in blocked_orb]
            c_start = ManimColor(pulse_col)
            c_block = ManimColor(blocked_color)

            def _make_blocked_updater(
                _path=path,
                _ops=base_ops,
                _c0=c_start,
                _c1=c_block,
            ):
                def _update(mob, alpha):
                    # Travel up to 44% (just before the midpoint cut) and dissipate in red
                    prop = min(alpha / 0.65, 1.0) * 0.44
                    mob.move_to(_path.point_from_proportion(prop))
                    if alpha < 0.6:
                        op_scale = min(alpha / 0.12, 1.0)
                        cur_col = _c0
                    else:
                        t = (alpha - 0.6) / 0.4
                        op_scale = max(1.0 - t, 0.0)
                        cur_col = interpolate_color(_c0, _c1, min(t * 2.0, 1.0))
                    for sub, bop in zip(mob, _ops):
                        sub.set_fill(color=cur_col, opacity=bop * op_scale)

                return _update

            animations.append(
                UpdateFromAlphaFunc(
                    blocked_orb, _make_blocked_updater(), run_time=run_time, remover=True
                )
            )
            continue

        if style in ("flash", "both"):
            flash_path = path.copy().set_stroke(color=pulse_col, width=flash_w, opacity=1.0)
            animations.append(
                ShowPassingFlash(flash_path, time_width=time_width, run_time=run_time)
            )

        if style in ("ball", "both"):
            orb = create_glowing_node(
                center=path.point_from_proportion(0.0),
                color=pulse_col,
                radius=orb_r,
                glow_layers=glow_layers,
                max_scale=2.2,
                core_stroke_width=0.0,
            )
            orb.add(
                Dot(
                    point=path.point_from_proportion(0.0),
                    radius=orb_r * 0.4,
                    color=WHITE,
                    fill_opacity=0.85,
                )
            )
            base_ops = [float(sub.get_fill_opacity()) for sub in orb]

            def _make_directed_orb_updater(_path=path, _ops=base_ops):
                def _update(mob, alpha):
                    mob.move_to(_path.point_from_proportion(alpha))
                    # Smooth fade-in at exit and fade-out into target arrowhead
                    fade_in = min(alpha / 0.1, 1.0)
                    fade_out = min((1.0 - alpha) / 0.12, 1.0)
                    op_scale = float(np.clip(min(fade_in, fade_out), 0.0, 1.0))
                    for sub, bop in zip(mob, _ops):
                        sub.set_fill(opacity=bop * op_scale)

                return _update

            animations.append(
                UpdateFromAlphaFunc(
                    orb, _make_directed_orb_updater(), run_time=run_time, remover=True
                )
            )

    if play and animations:
        scene.play(*animations, run_time=run_time)
    return animations


# ---------------------------------------------------------------------------
# Animated Attention / Adjacency Matrix Heatmap
# ---------------------------------------------------------------------------

class AttentionHeatmap(VGroup):
    """Animated 2D attention/adjacency matrix (`rows = sender i, cols = receiver j`)."""

    def __init__(
        self,
        cells,
        value_texts,
        row_labels,
        col_labels,
        axis_title_mobs,
        block_outlines,
        matrix,
        vmin,
        vmax,
        cmap_colors,
        cell_size,
        show_values,
        value_fmt,
        value_font_size,
        mask_zero,
        zero_color,
    ):
        items = []
        for row in cells:
            items.extend(row)
        for row in value_texts:
            for txt in row:
                if txt is not None:
                    items.append(txt)
        items.extend(block_outlines)
        items.extend(row_labels)
        items.extend(col_labels)
        items.extend(axis_title_mobs)
        super().__init__(*items)

        self.cells = cells
        self.value_texts = value_texts
        self.row_labels = row_labels
        self.col_labels = col_labels
        self.axis_title_mobs = axis_title_mobs
        self.block_outlines = block_outlines
        self.matrix = np.array(matrix, dtype=float)
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.cmap_colors = tuple(cmap_colors)
        self.cell_size = float(cell_size)
        self.show_values = bool(show_values)
        self.value_fmt = value_fmt
        self.value_font_size = value_font_size
        self.mask_zero = bool(mask_zero)
        self.zero_color = zero_color


def create_attention_heatmap(
    matrix,
    row_labels=None,
    col_labels=None,
    cell_size=0.62,
    cmap_colors=("#f8fafc", "#38bdf8", "#1e3a8a"),
    vmin=0.0,
    vmax=1.0,
    show_values=True,
    value_fmt="{:.2f}",
    mask_zero=False,
    zero_color="#0f172a",
    grid_stroke_color="#cbd5e1",
    grid_stroke_width=1.0,
    label_color="#334155",
    label_font_size=16,
    value_font_size=14,
    axis_titles=("Sender (i)", "Receiver (j)"),
    block_outlines=None,
    center=ORIGIN,
):
    """Build an animated attention heatmap following the sender-row / receiver-column convention.

    Args:
        matrix (array-like): 2D numeric matrix of shape `(R, C)`.
        row_labels (list of str, optional): Labels for sender rows.
        col_labels (list of str, optional): Labels for receiver columns.
        cell_size (float, optional): Side length of each square cell in scene units.
        cmap_colors (tuple of str, optional): Color ramp from `vmin` to `vmax`.
        vmin (float, optional): Lower bound of colormap scaling. Defaults to 0.0.
        vmax (float, optional): Upper bound of colormap scaling. Defaults to 1.0.
        show_values (bool, optional): Render numeric value inside each cell. Defaults to True.
        value_fmt (str, optional): Format string for cell values. Defaults to `"{:.2f}"`.
        mask_zero (bool, optional): Render exact `0.0` cells in `zero_color` (useful for
            anatomically masked block-diagonal connectomes). Defaults to False.
        zero_color (str, optional): Fill color for masked zero cells. Defaults to `"#0f172a"`.
        grid_stroke_color (str, optional): Cell border stroke color. Defaults to `"#cbd5e1"`.
        grid_stroke_width (float, optional): Cell border stroke width. Defaults to 1.0.
        label_color (str, optional): Row/column label text color. Defaults to `"#334155"`.
        label_font_size (int, optional): Row/column label font size. Defaults to 16.
        value_font_size (int, optional): Cell number font size. Defaults to 14.
        axis_titles (tuple or None, optional): `(row_title, col_title)` captions, or `None`.
        block_outlines (list of tuples, optional): Regional block highlights as
            `(row_indices, col_indices, stroke_color, stroke_width)`.
        center (np.ndarray, optional): Target 3D center of the heatmap group. Defaults to `ORIGIN`.

    Returns:
        AttentionHeatmap: VGroup subclass exposing `.cells`, `.value_texts`, `.matrix`.
    """
    mat = np.asarray(matrix, dtype=float)
    n_rows, n_cols = mat.shape

    cells = []
    value_texts = []
    grid_w = n_cols * cell_size
    grid_h = n_rows * cell_size

    for r in range(n_rows):
        row_cells = []
        row_texts = []
        for c in range(n_cols):
            val = float(mat[r, c])
            is_masked = mask_zero and abs(val) < 1e-9
            fill_col = (
                ManimColor(zero_color)
                if is_masked
                else _sample_colormap(val, vmin=vmin, vmax=vmax, cmap_colors=cmap_colors)
            )
            cx = -grid_w / 2.0 + (c + 0.5) * cell_size
            cy = grid_h / 2.0 - (r + 0.5) * cell_size

            rect = Square(
                side_length=cell_size,
                fill_color=fill_col,
                fill_opacity=1.0,
                stroke_color=grid_stroke_color,
                stroke_width=grid_stroke_width,
            ).move_to(np.array([cx, cy, 0.0]))
            row_cells.append(rect)

            if show_values:
                txt_str = "0" if is_masked else value_fmt.format(val)
                txt_col = (
                    "#64748b" if is_masked else _contrast_text_color(fill_col)
                )
                txt = Text(txt_str, font_size=value_font_size, color=txt_col)
                txt.move_to(rect.get_center())
                row_texts.append(txt)
            else:
                row_texts.append(None)
        cells.append(row_cells)
        value_texts.append(row_texts)

    outline_mobs = []
    if block_outlines:
        for r_indices, c_indices, b_col, b_width in block_outlines:
            r_idx = list(r_indices)
            c_idx = list(c_indices)
            sub_cells = VGroup(*[cells[r][c] for r in r_idx for c in c_idx])
            frame = Rectangle(
                width=sub_cells.width,
                height=sub_cells.height,
                stroke_color=b_col,
                stroke_width=b_width,
                fill_opacity=0.0,
            ).move_to(sub_cells.get_center())
            outline_mobs.append(frame)

    row_lbl_mobs = []
    if row_labels is not None:
        for r, lbl in enumerate(row_labels[:n_rows]):
            t = Text(str(lbl), font_size=label_font_size, color=label_color)
            t.next_to(cells[r][0], LEFT, buff=0.16)
            row_lbl_mobs.append(t)

    col_lbl_mobs = []
    if col_labels is not None:
        for c, lbl in enumerate(col_labels[:n_cols]):
            t = Text(str(lbl), font_size=label_font_size, color=label_color)
            t.next_to(cells[0][c], UP, buff=0.14)
            col_lbl_mobs.append(t)

    axis_title_mobs = []
    if axis_titles is not None:
        row_title_str, col_title_str = axis_titles
        grid_group = VGroup(*[cell for row in cells for cell in row])
        if row_title_str:
            ref_left = VGroup(*row_lbl_mobs) if row_lbl_mobs else grid_group
            rt = Text(str(row_title_str), font_size=label_font_size, color=label_color)
            rt.rotate(PI / 2.0)
            rt.next_to(ref_left, LEFT, buff=0.22)
            rt.set_y(grid_group.get_center()[1])
            axis_title_mobs.append(rt)
        if col_title_str:
            ref_top = VGroup(*col_lbl_mobs) if col_lbl_mobs else grid_group
            ct = Text(str(col_title_str), font_size=label_font_size, color=label_color)
            ct.next_to(ref_top, UP, buff=0.18)
            ct.set_x(grid_group.get_center()[0])
            axis_title_mobs.append(ct)

    heatmap = AttentionHeatmap(
        cells=cells,
        value_texts=value_texts,
        row_labels=row_lbl_mobs,
        col_labels=col_lbl_mobs,
        axis_title_mobs=axis_title_mobs,
        block_outlines=outline_mobs,
        matrix=mat,
        vmin=vmin,
        vmax=vmax,
        cmap_colors=cmap_colors,
        cell_size=cell_size,
        show_values=show_values,
        value_fmt=value_fmt,
        value_font_size=value_font_size,
        mask_zero=mask_zero,
        zero_color=zero_color,
    )
    heatmap.move_to(np.array(center, dtype=float))
    return heatmap


def update_attention_heatmap(
    scene,
    heatmap,
    new_matrix,
    play=True,
    run_time=0.8,
):
    """Smoothly transition cell colors and numeric labels of an `AttentionHeatmap`.

    Args:
        scene (Scene): The active Manim Scene context.
        heatmap (AttentionHeatmap): Heatmap returned by `create_attention_heatmap`.
        new_matrix (array-like): Updated 2D matrix matching `heatmap.matrix.shape`.
        play (bool, optional): If True, executes `scene.play` directly. Defaults to True.
        run_time (float, optional): Transition duration. Defaults to 0.8.

    Returns:
        list: List of Animation objects.
    """
    mat = np.asarray(new_matrix, dtype=float)
    n_rows, n_cols = mat.shape
    if (n_rows, n_cols) != heatmap.matrix.shape:
        raise ValueError(
            f"Matrix shape {mat.shape} does not match heatmap shape {heatmap.matrix.shape}."
        )

    animations = []
    for r in range(n_rows):
        for c in range(n_cols):
            val = float(mat[r, c])
            is_masked = heatmap.mask_zero and abs(val) < 1e-9
            fill_col = (
                ManimColor(heatmap.zero_color)
                if is_masked
                else _sample_colormap(
                    val,
                    vmin=heatmap.vmin,
                    vmax=heatmap.vmax,
                    cmap_colors=heatmap.cmap_colors,
                )
            )
            rect = heatmap.cells[r][c]
            animations.append(rect.animate.set_fill(color=fill_col, opacity=1.0))

            if heatmap.show_values and heatmap.value_texts[r][c] is not None:
                txt_str = "0" if is_masked else heatmap.value_fmt.format(val)
                txt_col = "#64748b" if is_masked else _contrast_text_color(fill_col)
                target_txt = Text(
                    txt_str, font_size=heatmap.value_font_size, color=txt_col
                ).move_to(rect.get_center())
                animations.append(Transform(heatmap.value_texts[r][c], target_txt))

    heatmap.matrix = mat.copy()
    if play and animations:
        scene.play(*animations, run_time=run_time)
    return animations


def highlight_heatmap_column(
    scene,
    heatmap,
    col_idx,
    color="#f59e0b",
    stroke_width=4.0,
    show_sum_badge=True,
    sum_label=None,
    badge_font_size=15,
    play=True,
    run_time=0.5,
):
    """Spotlight a receiver column `col_idx` to illustrate the normalized input budget (`Σ α_ij = 1`).

    Args:
        scene (Scene): The active Manim Scene context.
        heatmap (AttentionHeatmap): Target heatmap.
        col_idx (int): Zero-based receiver column index.
        color (str, optional): Highlight frame and badge color. Defaults to `"#f59e0b"`.
        stroke_width (float, optional): Frame border thickness. Defaults to 4.0.
        show_sum_badge (bool, optional): Attach a `Σ = <sum>` label below the column.
        sum_label (str, optional): Custom badge string overriding the computed column sum.
        badge_font_size (int, optional): Font size of the sum badge. Defaults to 15.
        play (bool, optional): If True, animates `FadeIn` directly. Defaults to True.
        run_time (float, optional): Animation duration. Defaults to 0.5.

    Returns:
        VGroup: Highlight frame (and optional sum badge) so the caller can later move or fade it out.
    """
    col_cells = VGroup(*[heatmap.cells[r][col_idx] for r in range(len(heatmap.cells))])
    frame = RoundedRectangle(
        width=col_cells.width + 0.08,
        height=col_cells.height + 0.08,
        corner_radius=0.06,
        stroke_color=color,
        stroke_width=stroke_width,
        fill_opacity=0.0,
    ).move_to(col_cells.get_center())

    highlight = VGroup(frame)
    if show_sum_badge:
        col_sum = float(np.sum(heatmap.matrix[:, col_idx]))
        label_str = sum_label if sum_label is not None else f"Σ = {col_sum:.2f}"
        badge = Text(label_str, font_size=badge_font_size, color=color, weight=BOLD)
        badge.next_to(frame, DOWN, buff=0.14)
        highlight.add(badge)

    if play:
        scene.play(FadeIn(highlight), run_time=run_time)
    return highlight


# ---------------------------------------------------------------------------
# Hierarchical Compartments & Spatial Pooling (Level 0 -> Level 1 -> Level 2)
# ---------------------------------------------------------------------------

class CompartmentBox(VGroup):
    """Labeled rounded container representing a cortical array, region, or GNN tier."""

    def __init__(self, box, title=None, subtitle=None):
        items = [box]
        if title is not None:
            items.append(title)
        if subtitle is not None:
            items.append(subtitle)
        super().__init__(*items)
        self.box = box
        self.title = title
        self.subtitle = subtitle


def create_compartment_box(
    target=None,
    title="",
    subtitle=None,
    color="#2563eb",
    fill_opacity=0.08,
    stroke_width=2.5,
    corner_radius=0.18,
    buff=0.35,
    title_position="top",
    title_font_size=18,
    title_color=None,
    dashed=False,
    width=None,
    height=None,
    center=ORIGIN,
):
    """Create a labeled anatomical/hierarchical compartment frame around mobjects or fixed dimensions.

    Args:
        target (Mobject or list of Mobject, optional): Mobject(s) to wrap. If None, uses
            explicit `width`, `height`, and `center`.
        title (str, optional): Compartment label (e.g., `"46v"`, `"F5hand"`, `"vlPFC"`).
        subtitle (str, optional): Secondary caption placed below the title.
        color (str, optional): Border and translucent fill tint. Defaults to `"#2563eb"`.
        fill_opacity (float, optional): Background tint opacity. Defaults to 0.08.
        stroke_width (float, optional): Border stroke width. Defaults to 2.5.
        corner_radius (float, optional): Rounded corner radius. Defaults to 0.18.
        buff (float, optional): Padding around `target`. Defaults to 0.35.
        title_position (str, optional): `"top"`, `"bottom"`, `"top_inside"`, or `"bottom_inside"`.
            Defaults to `"top"`.
        title_font_size (int, optional): Font size for the title. Defaults to 18.
        title_color (str, optional): Title text color. Defaults to `color`.
        dashed (bool, optional): Render the border as a dashed line. Defaults to False.
        width (float, optional): Explicit box width when `target` is None.
        height (float, optional): Explicit box height when `target` is None.
        center (np.ndarray, optional): Explicit box center when `target` is None.

    Returns:
        CompartmentBox: VGroup subclass exposing `.box`, `.title`, and `.subtitle`.
    """
    if target is not None:
        wrapped = target if isinstance(target, Mobject) else VGroup(*target)
        box_w = float(wrapped.width) + 2.0 * float(buff)
        box_h = float(wrapped.height) + 2.0 * float(buff)
        box_center = wrapped.get_center()
        if title and title_position in ("top_inside", "bottom_inside"):
            extra = 0.38 if subtitle is None else 0.62
            box_h += extra
            shift_dir = UP if title_position == "top_inside" else DOWN
            box_center = box_center + shift_dir * (extra / 2.0)
    else:
        box_w = float(width if width is not None else 3.0)
        box_h = float(height if height is not None else 2.0)
        box_center = np.array(center, dtype=float)

    base_rect = RoundedRectangle(
        width=box_w,
        height=box_h,
        corner_radius=corner_radius,
        stroke_color=color,
        stroke_width=stroke_width,
        fill_color=color,
        fill_opacity=fill_opacity,
    ).move_to(box_center)

    if dashed:
        fill_bg = base_rect.copy().set_stroke(width=0.0, opacity=0.0)
        dashed_outline = DashedVMobject(
            base_rect.copy().set_fill(opacity=0.0), num_dashes=max(int((box_w + box_h) * 4), 12)
        )
        box_mob = VGroup(fill_bg, dashed_outline)
    else:
        box_mob = base_rect

    t_col = title_color if title_color is not None else color
    title_mob = None
    subtitle_mob = None

    if title:
        title_mob = Text(str(title), font_size=title_font_size, color=t_col, weight=BOLD)
        if title_position == "top":
            title_mob.next_to(base_rect, UP, buff=0.12)
        elif title_position == "bottom":
            title_mob.next_to(base_rect, DOWN, buff=0.12)
        elif title_position == "top_inside":
            title_mob.move_to(base_rect.get_top() + DOWN * 0.24)
        elif title_position == "bottom_inside":
            title_mob.move_to(base_rect.get_bottom() + UP * 0.24)
        else:
            raise ValueError(
                f"Unknown title_position '{title_position}'. "
                "Choose from: 'top', 'bottom', 'top_inside', 'bottom_inside'."
            )

        if subtitle:
            subtitle_mob = Text(
                str(subtitle), font_size=max(title_font_size - 4, 10), color=t_col
            ).next_to(title_mob, DOWN, buff=0.06)

    return CompartmentBox(box=box_mob, title=title_mob, subtitle=subtitle_mob)


def animate_hierarchical_pooling(
    scene,
    source_mobjects,
    target_mobject,
    color="#38bdf8",
    curved=True,
    show_funnel=True,
    keep_funnel=False,
    funnel_opacity=0.3,
    funnel_width=2.0,
    ball_radius=0.075,
    glow_layers=2,
    pulse_target=True,
    play=True,
    run_time=0.95,
):
    """Animate scatter sum-pooling streams converging from lower-tier nodes into an upper-tier node.

    Args:
        scene (Scene): The active Manim Scene context.
        source_mobjects (list of Mobject): Lower-tier node mobjects (e.g., channels or arrays).
        target_mobject (Mobject): Upper-tier pooled node mobject (e.g., array or cortical region).
        color (str, optional): Color of pooling streams and orbs. Defaults to `"#38bdf8"`.
        curved (bool, optional): Use smooth S-curve `CubicBezier` connectors instead of straight
            lines. Defaults to True.
        show_funnel (bool, optional): Display translucent pooling funnel lines during flow.
        keep_funnel (bool, optional): Keep the funnel lines on screen after the animation completes.
        funnel_opacity (float, optional): Opacity of funnel connector curves. Defaults to 0.3.
        funnel_width (float, optional): Stroke width of funnel connector curves. Defaults to 2.0.
        ball_radius (float, optional): Core radius of pooling orbs. Defaults to 0.075.
        glow_layers (int, optional): Halo layers on each pooling orb. Defaults to 2.
        pulse_target (bool, optional): Trigger a subtle `Indicate` flash on `target_mobject`
            upon arrival (when `play=True`). Defaults to True.
        play (bool, optional): If True, executes `scene.play` directly. Defaults to True.
        run_time (float, optional): Pooling flow duration. Defaults to 0.95.

    Returns:
        VGroup or list: Funnel `VGroup` if `play=True` (empty if `not keep_funnel`),
        or `list[Animation]` if `play=False`.
    """
    dst_pos = target_mobject.get_center()
    paths = []

    for src in source_mobjects:
        src_pos = src.get_center()
        if curved:
            delta = dst_pos - src_pos
            # Smooth vertical or horizontal S-curve depending on dominant pooling axis
            if abs(delta[1]) >= abs(delta[0]):
                c1 = src_pos + np.array([0.0, delta[1] * 0.52, 0.0])
                c2 = dst_pos - np.array([0.0, delta[1] * 0.45, 0.0])
            else:
                c1 = src_pos + np.array([delta[0] * 0.52, 0.0, 0.0])
                c2 = dst_pos - np.array([delta[0] * 0.45, 0.0, 0.0])
            curve = CubicBezier(src_pos, c1, c2, dst_pos)
        else:
            curve = Line(src_pos, dst_pos)
        curve.set_stroke(color=color, width=funnel_width, opacity=funnel_opacity)
        paths.append(curve)

    funnel = VGroup(*paths)
    orb_anims = []

    for curve in paths:
        orb = create_glowing_node(
            center=curve.point_from_proportion(0.0),
            color=color,
            radius=ball_radius,
            glow_layers=glow_layers,
            max_scale=2.1,
            core_stroke_width=0.0,
        )
        orb.add(
            Dot(
                point=curve.point_from_proportion(0.0),
                radius=ball_radius * 0.4,
                color=WHITE,
                fill_opacity=0.85,
            )
        )
        base_ops = [float(sub.get_fill_opacity()) for sub in orb]

        def _make_pool_updater(_curve=curve, _ops=base_ops):
            def _update(mob, alpha):
                mob.move_to(_curve.point_from_proportion(alpha))
                fade_in = min(alpha / 0.12, 1.0)
                fade_out = min((1.0 - alpha) / 0.15, 1.0)
                op_scale = float(np.clip(min(fade_in, fade_out), 0.0, 1.0))
                for sub, bop in zip(mob, _ops):
                    sub.set_fill(opacity=bop * op_scale)

            return _update

        orb_anims.append(
            UpdateFromAlphaFunc(orb, _make_pool_updater(), run_time=run_time, remover=True)
        )

    if not play:
        anims = []
        if show_funnel and len(funnel) > 0:
            anims.append(FadeIn(funnel, run_time=run_time * 0.3))
        anims.extend(orb_anims)
        return anims

    if show_funnel and len(funnel) > 0:
        scene.play(Create(funnel), run_time=0.35)

    if orb_anims:
        scene.play(*orb_anims, run_time=run_time)

    if pulse_target:
        scene.play(
            Indicate(target_mobject, color=color, scale_factor=1.18),
            run_time=0.35,
        )

    if show_funnel and not keep_funnel and len(funnel) > 0:
        scene.play(FadeOut(funnel), run_time=0.3)
        return VGroup()

    return funnel if keep_funnel else VGroup()


# ---------------------------------------------------------------------------
# Virtual Pathway Lesions (In Silico Edge Severing & Restoration)
# ---------------------------------------------------------------------------

def _build_lesion_marker(point, color="#ef4444", size=0.22):
    """Build a crisp red surgical cut `×` badge centered at `point`."""
    half = float(size) / 2.0
    backing = Circle(
        radius=half * 1.15,
        fill_color=color,
        fill_opacity=0.18,
        stroke_color=color,
        stroke_width=1.8,
    ).move_to(point)
    slash1 = Line(
        point + np.array([-half * 0.72, -half * 0.72, 0.0]),
        point + np.array([half * 0.72, half * 0.72, 0.0]),
        color=color,
        stroke_width=3.8,
    )
    slash2 = Line(
        point + np.array([-half * 0.72, half * 0.72, 0.0]),
        point + np.array([half * 0.72, -half * 0.72, 0.0]),
        color=color,
        stroke_width=3.8,
    )
    return VGroup(backing, slash1, slash2)


def animate_edge_lesion(
    scene,
    dir_graph,
    edges,
    lesion_color="#ef4444",
    dim_opacity=0.14,
    show_cut_marker=True,
    marker_size=0.24,
    dashed_remnant=True,
    play=True,
    run_time=0.65,
):
    """Surgically sever one or more directed edges on a `DirectedAttentionGraph`.

    Leaves all untouched edges and self-loops intact, records lesioned edges on
    `dir_graph.lesioned_edges` so subsequent pulses block/skip them, and stores
    pre-lesion styling for reversible restoration via `restore_lesioned_edges`.

    Args:
        scene (Scene): The active Manim Scene context.
        dir_graph (DirectedAttentionGraph): Target directed graph.
        edges (list of tuples): Directed `(u, v)` edges to sever (e.g., `[("vlPFC", "PMv")]`).
        lesion_color (str, optional): Color of cut markers and flashes. Defaults to `"#ef4444"`.
        dim_opacity (float, optional): Residual opacity of severed pathway. Defaults to 0.14.
        show_cut_marker (bool, optional): Place a red `×` marker at the edge midpoint.
        marker_size (float, optional): Size of the `×` cut marker. Defaults to 0.24.
        dashed_remnant (bool, optional): Replace solid arrow with a faint dashed remnant curve.
        play (bool, optional): If True, executes `scene.play` directly. Defaults to True.
        run_time (float, optional): Lesion animation duration. Defaults to 0.65.

    Returns:
        VGroup or list: Group of created lesion markers (when `play=True`), or
        `list[Animation]` (when `play=False`).
    """
    animations = []
    created_markers = VGroup()

    for edge_key in edges:
        if edge_key not in dir_graph.edges or edge_key in dir_graph.lesioned_edges:
            continue

        edge_mob = dir_graph.edges[edge_key]
        path = dir_graph.edge_paths[edge_key]
        params = dir_graph.edge_style_params
        orig_w, orig_op = _weight_to_style(
            dir_graph.weights.get(edge_key, 0.5),
            min_width=params["min_width"],
            max_width=params["max_width"],
            min_opacity=params["min_opacity"],
            max_opacity=params["max_opacity"],
        )
        orig_col = dir_graph.edge_base_colors.get(edge_key, "#64748b")
        dir_graph.pre_lesion_styles[edge_key] = (orig_col, orig_w, orig_op)
        dir_graph.lesioned_edges.add(edge_key)

        target_op = 0.0 if dashed_remnant else dim_opacity
        animations.extend(_animate_directed_edge_style(edge_mob, lesion_color, 1.5, target_op))

        if dashed_remnant:
            remnant = DashedVMobject(
                path.copy().set_stroke(
                    color=lesion_color, width=2.0, opacity=min(dim_opacity + 0.22, 0.55)
                ),
                num_dashes=10,
            )
            dir_graph.lesion_remnants[edge_key] = remnant
            animations.append(FadeIn(remnant))

        if show_cut_marker:
            mid_pt = path.point_from_proportion(0.5)
            marker = _build_lesion_marker(mid_pt, color=lesion_color, size=marker_size)
            dir_graph.lesion_markers[edge_key] = marker
            created_markers.add(marker)
            animations.append(GrowFromCenter(marker))
            animations.append(
                Flash(
                    mid_pt,
                    color=lesion_color,
                    flash_radius=marker_size * 1.15,
                    num_lines=8,
                    line_length=0.14,
                    run_time=run_time,
                )
            )

    if play:
        if animations:
            scene.play(*animations, run_time=run_time)
        return created_markers
    return animations


def restore_lesioned_edges(
    scene,
    dir_graph,
    edges=None,
    play=True,
    run_time=0.6,
):
    """Reversibly restore previously severed edges on a `DirectedAttentionGraph`.

    Args:
        scene (Scene): The active Manim Scene context.
        dir_graph (DirectedAttentionGraph): Target directed graph.
        edges (list of tuples, optional): Subset of lesioned `(u, v)` edges to restore.
            If None, restores all currently lesioned edges.
        play (bool, optional): If True, executes `scene.play` directly. Defaults to True.
        run_time (float, optional): Restoration duration. Defaults to 0.6.

    Returns:
        list: List of Animation objects.
    """
    target_edges = (
        list(dir_graph.lesioned_edges) if edges is None else list(edges)
    )
    animations = []

    for edge_key in target_edges:
        if edge_key not in dir_graph.lesioned_edges:
            continue
        dir_graph.lesioned_edges.discard(edge_key)

        orig_col, orig_w, orig_op = dir_graph.pre_lesion_styles.pop(
            edge_key,
            (dir_graph.edge_base_colors.get(edge_key, "#64748b"), 3.0, 0.85),
        )
        # Recompute from current weight in case weights were updated while lesioned
        params = dir_graph.edge_style_params
        if edge_key in dir_graph.weights:
            orig_w, orig_op = _weight_to_style(
                dir_graph.weights[edge_key],
                min_width=params["min_width"],
                max_width=params["max_width"],
                min_opacity=params["min_opacity"],
                max_opacity=params["max_opacity"],
            )

        if edge_key in dir_graph.edges:
            animations.extend(
                _animate_directed_edge_style(dir_graph.edges[edge_key], orig_col, orig_w, orig_op)
            )

        marker = dir_graph.lesion_markers.pop(edge_key, None)
        if marker is not None:
            animations.append(FadeOut(marker, scale=0.5))

        remnant = dir_graph.lesion_remnants.pop(edge_key, None)
        if remnant is not None:
            animations.append(FadeOut(remnant))

    if play and animations:
        scene.play(*animations, run_time=run_time)
    return animations
