"""
GNN Animation Utilities Module

This module provides helper functions to simplify constructing graphs, 
styling vertices/edges, attaching feature matrices, and animating message
passing mechanics using Manim.
"""

from manim import *
import numpy as np

def create_styled_graph(
    vertices,
    edges,
    layout,
    default_color="#38bdf8",
    default_edge_color="#64748b",
    default_edge_width=3,
    default_radius=0.25,
    vertex_config=None,
    edge_config=None
):
    """Creates and returns a Manim Graph object styled to fit our dark theme.

    Args:
        vertices (list): List of node identifiers (e.g., [1, 2, 3]).
        edges (list of tuples): List of edge tuples (e.g., [(1, 2), (2, 3)]).
        layout (dict): A dictionary mapping node IDs to numpy coordinate arrays (e.g. {1: np.array([x, y, z])}).
        default_color (str, optional): Default fill color for nodes. Defaults to "#38bdf8".
        default_edge_color (str, optional): Default stroke color for edges. Defaults to "#64748b".
        default_edge_width (int, optional): Default stroke width for edges. Defaults to 3.
        default_radius (float, optional): Default radius for nodes. Defaults to 0.25.
        vertex_config (dict, optional): Custom configuration dictionary for vertices. If keys match
            node IDs, overrides style per-node. Defaults to None.
        edge_config (dict, optional): Custom configuration dictionary for edges. Defaults to None.

    Returns:
        Graph: Styled Manim Graph mobject.
    """
    # Define default baseline vertex styling
    final_vertex_config = {"fill_color": default_color, "radius": default_radius, "stroke_color": WHITE}
    if vertex_config:
        final_vertex_config.update(vertex_config)

    # Resolve per-node overrides if present
    if vertex_config:
        for v in vertices:
            if v in vertex_config and isinstance(vertex_config[v], dict):
                base = {"fill_color": default_color, "radius": default_radius, "stroke_color": WHITE}
                base.update(vertex_config[v])
                final_vertex_config[v] = base

    # Define default baseline edge styling
    final_edge_config = {"stroke_color": default_edge_color, "stroke_width": default_edge_width}
    if edge_config:
        final_edge_config.update(edge_config)
        
    return Graph(
        vertices,
        edges,
        layout=layout,
        vertex_config=final_vertex_config,
        edge_config=final_edge_config
    )

def highlight_nodes(scene, graph, node_colors, play=True, run_time=0.6):
    """Updates the fill color of multiple nodes.

    Args:
        scene (Scene): The active Manim Scene context.
        graph (Graph): The Manim Graph containing the vertices.
        node_colors (dict): Mapping of {node_id: hex_color_string}.
        play (bool, optional): If True, executes scene.play directly. If False, returns the 
            animation objects for composition. Defaults to True.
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

def highlight_edges(scene, graph, edges_to_highlight, color, width=5, opacity=1.0, play=True, run_time=0.6):
    """Highlights a subset of edges, handling undirected key lookups.

    Args:
        scene (Scene): The active Manim Scene context.
        graph (Graph): The Manim Graph containing the edges.
        edges_to_highlight (list of tuples): List of edge tuples.
        color (str): Highlight hex color.
        width (int, optional): Highlight stroke width. Defaults to 5.
        opacity (float, optional): Stroke opacity. Defaults to 1.0.
        play (bool, optional): If True, executes scene.play directly. If False, returns the 
            animation objects for composition. Defaults to True.
        run_time (float, optional): Animation duration. Defaults to 0.6.

    Returns:
        list: List of Animation objects.
    """
    animations = []
    for edge in edges_to_highlight:
        key = edge
        # Check reverse key to support undirected lookup
        if key not in graph.edges:
            key = (edge[1], edge[0])
        if key in graph.edges:
            animations.append(graph.edges[key].animate.set_stroke(color=color, width=width, opacity=opacity))
    if play and animations:
        scene.play(*animations, run_time=run_time)
    return animations

def animate_message_passing(scene, graph, target_node, neighbors, message_color=None, run_time=1.5):
    """Animates message dots flowing along edges from neighbors to a central target node.

    Args:
        scene (Scene): The active Manim Scene context.
        graph (Graph): The Manim Graph object.
        target_node (int): Node ID representing the target aggregator.
        neighbors (list): Node IDs representing local neighbors.
        message_color (str, optional): Overriding dot color. Defaults to matching source node colors.
        run_time (float, optional): Animation duration. Defaults to 1.5.
    """
    target_pos = graph.vertices[target_node].get_center()
    dots = []
    animations = []
    
    # Create a moving dot on each neighbor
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
        
    # Remove transient dot objects from the scene graph
    for dot in dots:
        scene.remove(dot)

def attach_feature_vector(scene, graph, node_id, values, direction=UP, buff=0.2, color="#ff79c6", play=True):
    """Attaches a column matrix next to a node representing its feature vector.

    Args:
        scene (Scene): The active Manim Scene context.
        graph (Graph): The Manim Graph object.
        node_id (int): Node ID to place the vector next to.
        values (list): Numeric vector values.
        direction (np.array, optional): Direction relative to the node. Defaults to UP.
        buff (float, optional): Offset buffer distance. Defaults to 0.2.
        color (str, optional): Bracket border color. Defaults to "#ff79c6".
        play (bool, optional): If True, executes scene.play directly. If False, returns the mobject.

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
