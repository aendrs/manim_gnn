"""
GNN Animation Utilities Module

This module provides helper functions and mobject wrappers to simplify
constructing graphs, styling vertices/edges, attaching feature vectors or
feature bar charts, visualizing 2D embedding spaces, animating message passing
and attention weights, and building Spiking GNN (SGNN) raster plots and
membrane potential gauges using Manim.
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
