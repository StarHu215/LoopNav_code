from __future__ import annotations

import textwrap
from dataclasses import dataclass
from io import BytesIO
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import matplotlib.patheffects as pe
from matplotlib.patches import FancyArrowPatch, Wedge
from scipy import ndimage


COLOR_UNKNOWN = np.array([255, 255, 255], dtype=np.uint8)
COLOR_FREE = np.array([200, 200, 200], dtype=np.uint8)
COLOR_EXPLORED_FREE = np.array([194, 246, 198], dtype=np.uint8)
COLOR_OBSTACLE_SOFT = np.array([100, 100, 100], dtype=np.uint8)
COLOR_OBSTACLE_HARD = np.array([0, 0, 0], dtype=np.uint8)

DEFAULT_MAP_HEIGHT_M = 1.8
DEFAULT_OBSTACLE_DILATE_M = 0.3
DEFAULT_REF_LEN_M = 0.1
DEFAULT_AGENT_ARROW_LEN_M = 0.5
DEFAULT_FRONTIER_ARROW_LEN_M = 1.0

DEFAULT_OBJECT_LABEL_SEP_VOXELS = 15.0
DEFAULT_OBJECT_LABEL_FONTSIZE = 8
DEFAULT_OBJECT_LABEL_MAX_CHARS = 28


def object_display_name(obj: Any, obj_id: int) -> str:
    """Resolve an object display name from a scene-graph entry."""
    if obj is None:
        return f"obj_{obj_id}"
    if isinstance(obj, dict):
        name = obj.get("class_name") or obj.get("name") or obj.get("label")
        if name is not None and str(name).strip():
            return str(name).strip()
        cid = obj.get("class_id")
        if cid is not None:
            return f"class_{cid}"
    return f"obj_{obj_id}"


def shorten_label(text: str, max_chars: int = DEFAULT_OBJECT_LABEL_MAX_CHARS) -> str:
    t = str(text).strip().replace("\n", " ")
    if len(t) <= max_chars:
        return t
    return t[: max_chars - 1] + "…"


def label_text_xy_for_object(
    obj_row: float,
    obj_col: float,
    hub_row: float,
    hub_col: float,
    slot_index: int,
    num_slots: int,
    sep_voxels: float,
) -> Tuple[float, float]:
    """
    Choose a text-box anchor in voxel coordinates.

    The coordinates follow ``imshow`` conventions: x is the column and y is
    the row. Place the text along a slot-based direction around ``hub`` so the
    annotation arrow points from the label to the object.
    """
    if num_slots <= 0:
        num_slots = 1
    base = 2.0 * np.pi * slot_index / num_slots + 0.35 * (slot_index % 3)
    # Prefer an outward unit direction from the hub in the (column, row) plane.
    v_row = obj_row - hub_row
    v_col = obj_col - hub_col
    n = float(np.hypot(v_row, v_col))
    if n > 1e-3:
        ur, uc = v_row / n, v_col / n
    else:
        ur, uc = np.sin(base), np.cos(base)
    # Add an orthogonal perturbation to reduce same-direction overlap.
    pr, pc = -uc * 0.25 * sep_voxels, ur * 0.25 * sep_voxels
    tr = obj_row + ur * sep_voxels + pr * np.sin(base)
    tc = obj_col + uc * sep_voxels + pc * np.cos(base)
    return float(tr), float(tc)


def draw_object_name_arrows(
    ax: Any,
    entries: List[Dict[str, Any]],
    *,
    fontsize: int = DEFAULT_OBJECT_LABEL_FONTSIZE,
    shorten_to: int = DEFAULT_OBJECT_LABEL_MAX_CHARS,
    zorder: int = 15,
    relax_grid_shape: Optional[Tuple[int, int]] = None,
) -> None:
    """
    Connect text labels to object points with arrows that point at the objects.

    Each ``entries`` item contains ``row``, ``col``, ``text``, ``edgecolor``,
    ``text_row``, and ``text_col`` in ``imshow`` data coordinates. When
    ``relax_grid_shape`` is ``(nrows, ncols)``, relax text anchors before
    drawing to reduce overlap.
    """
    if relax_grid_shape is not None and entries:
        nr, nc = int(relax_grid_shape[0]), int(relax_grid_shape[1])
        relax_object_label_positions(
            entries,
            nr,
            nc,
            fontsize=fontsize,
            shorten_to=shorten_to,
        )
    for e in entries:
        disp = shorten_label(e["text"], shorten_to)
        disp = "\n".join(textwrap.wrap(disp, width=max(10, shorten_to // 2)))
        ax.annotate(
            disp,
            xy=(e["col"], e["row"]),
            xytext=(e["text_col"], e["text_row"]),
            textcoords="data",
            fontsize=fontsize,
            ha="center",
            va="center",
            color="0.05",
            zorder=zorder,
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "white",
                "edgecolor": e["edgecolor"],
                "linewidth": 1.25,
                "alpha": 0.93,
            },
            arrowprops={
                "arrowstyle": "-|>",
                "color": e["edgecolor"],
                "lw": 1.35,
                "shrinkA": 2,
                "shrinkB": 5,
                "mutation_scale": 11,
                "connectionstyle": "arc3,rad=0",
            },
        )


@dataclass
class TopdownRasterInputs:
    """Store 2D fields used to build the top-down base map."""

    unoccupied_high: np.ndarray
    """Traversable area, including the island heuristic; nonzero means true."""
    unexplored: np.ndarray
    """Exploration state: 1 is unexplored and 0 is explored."""
    obstacle_map: Optional[np.ndarray] = None
    """Optional 2D obstacle projection at a fixed height."""
    grid_shape: Optional[Tuple[int, int]] = None
    """Optional canvas shape when no obstacle map is available."""


def build_topdown_rgb_map(
    unoccupied_high: np.ndarray,
    unexplored: np.ndarray,
    obstacle_map: Optional[np.ndarray],
    voxel_size: float,
    obstacle_dilate_m: float = DEFAULT_OBSTACLE_DILATE_M,
) -> np.ndarray:
    """
    Build an ``(H, W, 3)`` uint8 top-down RGB map.

    Later rules override earlier ones:

    1. Paint the full map white for unknown space.
    2. Paint traversable cells light gray.
    3. Paint explored traversable cells light green.
    4. Paint convolved obstacle regions dark gray or black.
    """
    h, w = unoccupied_high.shape[:2]
    if unexplored.shape[:2] != (h, w):
        raise ValueError(
            f"unexplored shape {unexplored.shape} != unoccupied_high {unoccupied_high.shape}"
        )
    ft_map = np.zeros((h, w, 3), dtype=np.uint8) + COLOR_UNKNOWN.reshape(1, 1, 3)

    u = unoccupied_high > 0
    ft_map[u] = COLOR_FREE

    explored = unexplored == 0
    ft_map[explored & u] = COLOR_EXPLORED_FREE

    if obstacle_map is not None:
        if obstacle_map.shape[:2] != (h, w):
            raise ValueError("obstacle_map shape mismatch")
        ks = max(1, int(obstacle_dilate_m / voxel_size))
        kernel = np.ones((ks, ks), dtype=float)
        conv = ndimage.convolve(obstacle_map.astype(float), kernel, mode="constant", cval=0.0)
        half = ks * ks / 2
        ft_map[(conv > 0) & (conv < half)] = COLOR_OBSTACLE_SOFT
        ft_map[conv >= half] = COLOR_OBSTACLE_HARD

    return ft_map


def extract_topdown_raster_inputs_from_planner(
    planner: Any,
    pts_normal_3d: np.ndarray,
    map_height_m: float = DEFAULT_MAP_HEIGHT_M,
) -> TopdownRasterInputs:
    """
    Extract base-map inputs from a ``TSDFPlanner`` instance.

    ``pts_normal_3d`` is an ``(x, y, z)`` metric position in normal
    coordinates. Call ``update_frontier_map`` first so ``planner.unexplored``
    is valid.
    """
    _, unoccupied_high = planner.get_island_around_pts(pts_normal_3d, height=map_height_m)
    if planner.unexplored is None:
        raise ValueError("planner.unexplored is None; call update_frontier_map first.")
    obstacle_map = None
    if getattr(planner, "_obstacle_vol_cpu", None) is not None:
        obstacle_map = planner.get_obstacle_map(height=map_height_m)
    return TopdownRasterInputs(
        unoccupied_high=unoccupied_high,
        unexplored=planner.unexplored,
        obstacle_map=obstacle_map,
    )


def build_topdown_rgb_from_inputs(
    inputs: TopdownRasterInputs,
    voxel_size: float,
    obstacle_dilate_m: float = DEFAULT_OBSTACLE_DILATE_M,
) -> np.ndarray:
    return build_topdown_rgb_map(
        inputs.unoccupied_high,
        inputs.unexplored,
        inputs.obstacle_map,
        voxel_size,
        obstacle_dilate_m=obstacle_dilate_m,
    )


def rad2vector(yaw: float) -> np.ndarray:
    """Convert yaw to the forward voxel-plane increment used by the planner."""
    return np.array([-np.sin(yaw), np.cos(yaw)], dtype=np.float64)


def compute_snapshot_wedge_params(
    obs_point_rowcol: np.ndarray,
    obj_points_rowcol: np.ndarray,
    angle_margin_deg: float = 5.0,
) -> Tuple[float, float, float]:
    """
    Compute snapshot-sector parameters for ``matplotlib.patches.Wedge``.

    ``obs_point_rowcol`` is the observation voxel ``[row, col]`` and
    ``obj_points_rowcol`` contains object-center voxels. The return value is
    ``(radius, theta1_deg, theta2_deg)`` using the project's ``atan2``
    convention.
    """
    if len(obj_points_rowcol) == 0:
        return 1.0, 0.0, 1.0
    obs = obs_point_rowcol.astype(float)
    obj_points_rowcol = np.asarray(obj_points_rowcol, dtype=float)
    obj_angles = [
        np.arctan2(obj_point[0] - obs[0], obj_point[1] - obs[1]) * 180.0 / np.pi
        for obj_point in obj_points_rowcol
    ]
    obj_angles = [a if a > 0 else a + 360.0 for a in obj_angles]
    if max(obj_angles) - min(obj_angles) > 180.0:
        obj_angles = [a - 360.0 if a > 180.0 else a for a in obj_angles]
    t1 = float(min(obj_angles) - angle_margin_deg)
    t2 = float(max(obj_angles) + angle_margin_deg)
    radius = float(np.linalg.norm(obj_points_rowcol - obs, axis=1).max())
    if radius < 1.0:
        radius = 1.0
    return radius, t1, t2


def clip_text_to_grid(
    text_row: float, text_col: float, nrows: int, ncols: int, margin: float = 3.0
) -> Tuple[float, float]:
    """Clamp a text anchor to the grid so it remains inside the canvas."""
    mr = float(max(margin, min(nrows - 1 - margin, text_row)))
    mc = float(max(margin, min(ncols - 1 - margin, text_col)))
    return mr, mc


def _approx_label_radius_voxels(
    text: str,
    *,
    shorten_to: int = DEFAULT_OBJECT_LABEL_MAX_CHARS,
    fontsize: int = DEFAULT_OBJECT_LABEL_FONTSIZE,
) -> float:
    """
    Approximate a text box's bounding-circle radius in voxel coordinates.

    This renderer-free heuristic follows the wrapping rules used by
    ``draw_object_name_arrows``.
    """
    disp = shorten_label(text, shorten_to)
    wrap_w = max(10, shorten_to // 2)
    lines = textwrap.wrap(disp, width=wrap_w) or [""]
    w_chars = max((len(line) for line in lines), default=1)
    h_lines = len(lines)
    # Approximate each character as 0.55 voxels at font size 8 and scale linearly.
    char_scale = 0.55 * (fontsize / float(DEFAULT_OBJECT_LABEL_FONTSIZE))
    half_w = w_chars * char_scale * 0.5 + 2.0
    half_h = h_lines * char_scale * 0.65 + 1.5
    return float(max(half_w, half_h))


def relax_object_label_positions(
    entries: List[Dict[str, Any]],
    nrows: int,
    ncols: int,
    *,
    margin: float = 3.0,
    iterations: int = 80,
    repulsion_gain: float = 0.65,
    anchor_gain: float = 0.12,
    fontsize: int = DEFAULT_OBJECT_LABEL_FONTSIZE,
    shorten_to: int = DEFAULT_OBJECT_LABEL_MAX_CHARS,
    rng: Optional[np.random.Generator] = None,
) -> None:
    """
    Relax annotation anchors with pairwise repulsion and weak attraction.

    Object endpoints remain fixed so arrows continue to point at map objects.
    The function updates ``text_row`` and ``text_col`` in place.
    """
    n = len(entries)
    if n <= 1:
        for e in entries:
            tr = float(e["text_row"])
            tc = float(e["text_col"])
            tr, tc = clip_text_to_grid(tr, tc, nrows, ncols, margin=margin)
            e["text_row"], e["text_col"] = tr, tc
        return

    rnd = rng if rng is not None else np.random.default_rng(0)
    pos = np.zeros((n, 2), dtype=np.float64)
    orig = np.zeros((n, 2), dtype=np.float64)
    rad = np.zeros(n, dtype=np.float64)
    for i, e in enumerate(entries):
        tr, tc = float(e["text_row"]), float(e["text_col"])
        orig[i, 0], orig[i, 1] = tr, tc
        pos[i, 0], pos[i, 1] = tr, tc
        rad[i] = _approx_label_radius_voxels(
            str(e.get("text", "")), shorten_to=shorten_to, fontsize=fontsize
        )

    min_sep = 1.25
    for _ in range(iterations):
        forces = np.zeros_like(pos)
        for i in range(n):
            for j in range(i + 1, n):
                d = pos[j] - pos[i]
                dist = float(np.hypot(d[0], d[1]))
                need = rad[i] + rad[j] + min_sep
                if dist < 1e-6:
                    ang = rnd.uniform(0.0, 2.0 * np.pi)
                    d = np.array([np.sin(ang), np.cos(ang)], dtype=np.float64) * 0.01
                    dist = float(np.hypot(d[0], d[1]))
                if dist < need:
                    push = (need - dist) * repulsion_gain
                    u = d / dist
                    forces[i] -= u * push
                    forces[j] += u * push
        # Pull labels weakly toward their anchors to avoid long arrows and edge crowding.
        forces += anchor_gain * (orig - pos)
        pos += forces
        for i in range(n):
            tr, tc = clip_text_to_grid(
                float(pos[i, 0]), float(pos[i, 1]), nrows, ncols, margin=margin
            )
            pos[i, 0], pos[i, 1] = tr, tc

    for i, e in enumerate(entries):
        e["text_row"] = float(pos[i, 0])
        e["text_col"] = float(pos[i, 1])


def build_object_label_annotation_entries(
    nrows: int,
    ncols: int,
    cur_voxel_rowcol: np.ndarray,
    snapshots: Optional[Dict[str, Any]],
    objects: Optional[Dict[int, Any]],
    habitat_center_to_voxel: Callable[[np.ndarray], np.ndarray],
    max_point: Any = None,
    *,
    draw_object_label_arrows: bool = True,
    label_sep_voxels: float = DEFAULT_OBJECT_LABEL_SEP_VOXELS,
    label_all_scene_objects: bool = False,
) -> List[Dict[str, Any]]:
    """
    Build object-label annotation entries for the shared renderer.

    The navigation pipeline can pass these entries to
    ``draw_object_name_arrows`` to overlay labels on existing axes.
    """
    if not draw_object_label_arrows or objects is None or snapshots is None:
        return []
    cur = np.asarray(cur_voxel_rowcol, dtype=float).reshape(2,)
    annotation_entries: List[Dict[str, Any]] = []
    seen_label_obj_ids: Set[int] = set()

    for _key, snapshot in snapshots.items():
        obs_point = np.asarray(snapshot.obs_point, dtype=float)[:2]
        valid_ids = [oid for oid in snapshot.cluster if oid in objects]
        if len(valid_ids) == 0:
            continue
        n_sl = max(len(valid_ids), 1)
        for slot_idx, obj_id in enumerate(valid_ids):
            if obj_id in seen_label_obj_ids:
                continue
            vox = habitat_center_to_voxel(np.asarray(objects[obj_id]["bbox"].center))
            row_f, col_f = float(vox[0]), float(vox[1])
            tr, tc = label_text_xy_for_object(
                row_f,
                col_f,
                obs_point[0],
                obs_point[1],
                slot_idx,
                n_sl,
                label_sep_voxels,
            )
            tr, tc = clip_text_to_grid(tr, tc, nrows, ncols)
            annotation_entries.append(
                {
                    "row": row_f,
                    "col": col_f,
                    "text": object_display_name(objects[obj_id], obj_id),
                    "edgecolor": snapshot.color,
                    "text_row": tr,
                    "text_col": tc,
                }
            )
            seen_label_obj_ids.add(obj_id)

    if max_point is not None and type(max_point).__name__ == "SnapShot":
        mp_ids = [oid for oid in max_point.cluster if oid in objects]
        n_mp = max(len(mp_ids), 1)
        for slot_idx, obj_id in enumerate(mp_ids):
            if obj_id in seen_label_obj_ids:
                continue
            vox = habitat_center_to_voxel(np.asarray(objects[obj_id]["bbox"].center))
            row_f, col_f = float(vox[0]), float(vox[1])
            tr, tc = label_text_xy_for_object(
                row_f,
                col_f,
                cur[0],
                cur[1],
                slot_idx,
                n_mp,
                label_sep_voxels * 1.05,
            )
            tr, tc = clip_text_to_grid(tr, tc, nrows, ncols)
            annotation_entries.append(
                {
                    "row": row_f,
                    "col": col_f,
                    "text": object_display_name(objects[obj_id], obj_id),
                    "edgecolor": "red",
                    "text_row": tr,
                    "text_col": tc,
                }
            )
            seen_label_obj_ids.add(obj_id)

    if label_all_scene_objects:
        all_ids = sorted(objects.keys())
        n_all = max(len(all_ids), 1)
        hub_r, hub_c = nrows / 2.0, ncols / 2.0
        for si, obj_id in enumerate(all_ids):
            if obj_id in seen_label_obj_ids:
                continue
            try:
                center = objects[obj_id]["bbox"].center
            except (KeyError, AttributeError):
                continue
            vox = habitat_center_to_voxel(np.asarray(center))
            row_f, col_f = float(vox[0]), float(vox[1])
            tr, tc = label_text_xy_for_object(
                row_f, col_f, hub_r, hub_c, si, n_all, label_sep_voxels
            )
            tr, tc = clip_text_to_grid(tr, tc, nrows, ncols)
            annotation_entries.append(
                {
                    "row": row_f,
                    "col": col_f,
                    "text": object_display_name(objects[obj_id], obj_id),
                    "edgecolor": "#2c3e50",
                    "text_row": tr,
                    "text_col": tc,
                }
            )
            seen_label_obj_ids.add(obj_id)

    return annotation_entries


def render_topdown_figure(
    rgb_map: np.ndarray,
    *,
    cur_voxel_rowcol: np.ndarray,
    yaw: float,
    voxel_size: float,
    snapshots: Optional[Dict[str, Any]] = None,
    objects: Optional[Dict[int, Any]] = None,
    habitat_center_to_voxel: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    frontiers: Optional[List[Any]] = None,
    max_point: Any = None,
    figsize: Tuple[float, float] = (8.0, 12.0),
    ref_len_m: float = DEFAULT_REF_LEN_M,
    agent_arrow_len_m: float = DEFAULT_AGENT_ARROW_LEN_M,
    frontier_arrow_len_m: float = DEFAULT_FRONTIER_ARROW_LEN_M,
    draw_object_label_arrows: bool = True,
    label_sep_voxels: float = DEFAULT_OBJECT_LABEL_SEP_VOXELS,
    label_fontsize: int = DEFAULT_OBJECT_LABEL_FONTSIZE,
    label_all_scene_objects: bool = False,
) -> Tuple[Any, Any]:
    """
    Overlay the agent, snapshot sectors, objects, and frontiers on ``rgb_map``.

    ``habitat_center_to_voxel`` maps an object bounding-box center in Habitat
    world coordinates to ``(row, col, ...)`` voxel indices. ``max_point`` is
    the selected snapshot or frontier and is highlighted in red. Object-label
    arrows are optional, and ``label_all_scene_objects`` can add labels for
    otherwise unannotated scene objects.
    """
    ref_scale = ref_len_m / voxel_size
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(rgb_map)
    ax.axis("off")

    nrows, ncols = rgb_map.shape[0], rgb_map.shape[1]
    cur = np.asarray(cur_voxel_rowcol, dtype=float).reshape(2,)
    orient = rad2vector(yaw)
    ax.scatter(
        cur[1],
        cur[0],
        color=(23 / 255, 188 / 255, 243 / 255),
        s=400,
        label="current",
    )
    end_x = cur[1] + orient[1] * (agent_arrow_len_m / ref_len_m) * ref_scale
    end_y = cur[0] + orient[0] * (agent_arrow_len_m / ref_len_m) * ref_scale
    ax.plot([cur[1], end_x], [cur[0], end_y], color="black", linewidth=5 * ref_scale)

    if (
        snapshots
        and objects
        and habitat_center_to_voxel is not None
    ):
        for _key, snapshot in snapshots.items():
            obs_point = np.asarray(snapshot.obs_point, dtype=float)[:2]
            valid_ids = [oid for oid in snapshot.cluster if oid in objects]
            if len(valid_ids) == 0:
                continue
            obj_points = [
                habitat_center_to_voxel(np.asarray(objects[oid]["bbox"].center))[:2]
                for oid in valid_ids
            ]
            obj_points_arr = np.stack(obj_points, axis=0)
            radius, t1, t2 = compute_snapshot_wedge_params(obs_point, obj_points_arr)

            wedge = Wedge(
                center=(obs_point[1], obs_point[0]),
                r=radius,
                theta1=t1,
                theta2=t2,
                color=snapshot.color,
                alpha=0.3,
            )
            max_snap = max_point
            is_chosen_snap = (
                max_snap is not None
                and type(max_snap).__name__ == "SnapShot"
                and getattr(max_snap, "image", None) is not None
                and getattr(max_snap, "image", None) == getattr(snapshot, "image", None)
            )
            if is_chosen_snap:
                ax.add_patch(
                    Wedge(
                        center=(obs_point[1], obs_point[0]),
                        r=radius,
                        theta1=t1,
                        theta2=t2,
                        facecolor="none",
                        edgecolor="red",
                        linewidth=7,
                    )
                )
            ax.add_patch(wedge)

            for obj_id in valid_ids:
                vox = habitat_center_to_voxel(np.asarray(objects[obj_id]["bbox"].center))
                row_f, col_f = float(vox[0]), float(vox[1])
                ax.scatter(col_f, row_f, color=snapshot.color, s=30)

        if max_point is not None and type(max_point).__name__ == "SnapShot":
            for obj_id in max_point.cluster:
                if obj_id not in objects:
                    continue
                vox = habitat_center_to_voxel(np.asarray(objects[obj_id]["bbox"].center))
                ax.scatter(vox[1], vox[0], color="r", s=30)

    if frontiers:
        for frontier in frontiers:
            pos = frontier.position
            ax.scatter(pos[1], pos[0], color="m", s=30, alpha=1.0)
            normal = np.asarray(frontier.orientation, dtype=float)
            dx, dy = normal * frontier_arrow_len_m / ref_len_m * ref_scale
            arrow = FancyArrowPatch(
                posA=(pos[1], pos[0]),
                posB=(pos[1] + dy, pos[0] + dx),
                arrowstyle="Simple, tail_width=0.5, head_width=5, head_length=5",
                linewidth=3,
                color="m",
                mutation_scale=1,
            )
            is_chosen_ft = (
                max_point is not None
                and type(max_point).__name__ == "Frontier"
                and frontier == max_point
            )
            if is_chosen_ft:
                ax.scatter(pos[1], pos[0], color="r", s=30, alpha=1.0)
                arrow.set_path_effects(
                    [pe.Stroke(linewidth=5, foreground="red"), pe.Normal()]
                )
            ax.add_patch(arrow)

    annotation_entries: List[Dict[str, Any]] = []
    if (
        draw_object_label_arrows
        and snapshots
        and objects
        and habitat_center_to_voxel is not None
    ):
        annotation_entries = build_object_label_annotation_entries(
            nrows,
            ncols,
            cur,
            snapshots,
            objects,
            habitat_center_to_voxel,
            max_point,
            draw_object_label_arrows=True,
            label_sep_voxels=label_sep_voxels,
            label_all_scene_objects=label_all_scene_objects,
        )
    if draw_object_label_arrows and annotation_entries:
        draw_object_name_arrows(
            ax,
            annotation_entries,
            fontsize=label_fontsize,
            relax_grid_shape=(nrows, ncols),
        )

    return fig, ax


def build_topdown_visualization_from_planner(
    planner: Any,
    pts_normal_3d: np.ndarray,
    cur_voxel_rowcol: np.ndarray,
    yaw: float,
    *,
    objects: Optional[Dict[int, Any]] = None,
    snapshots: Optional[Dict[str, Any]] = None,
    frontiers: Optional[List[Any]] = None,
    max_point: Any = None,
    map_height_m: float = DEFAULT_MAP_HEIGHT_M,
    figsize: Tuple[float, float] = (8.0, 12.0),
    **render_kwargs: Any,
) -> Tuple[np.ndarray, Any, Any]:
    inputs = extract_topdown_raster_inputs_from_planner(
        planner, pts_normal_3d, map_height_m=map_height_m
    )
    rgb = build_topdown_rgb_from_inputs(inputs, planner._voxel_size)
    to_vox = getattr(planner, "habitat2voxel", None)
    fig, ax = render_topdown_figure(
        rgb,
        cur_voxel_rowcol=cur_voxel_rowcol,
        yaw=yaw,
        voxel_size=planner._voxel_size,
        snapshots=snapshots,
        objects=objects,
        habitat_center_to_voxel=to_vox,
        frontiers=frontiers,
        max_point=max_point,
        figsize=figsize,
        **render_kwargs,
    )
    return rgb, fig, ax


def build_topdown_rgb_array_for_vlm(
    planner: Any,
    pts_habitat: np.ndarray,
    yaw: float,
    *,
    objects: Optional[Dict[int, Any]] = None,
    snapshots: Optional[Dict[str, Any]] = None,
    frontiers: Optional[List[Any]] = None,
    max_point: Any = None,
    map_height_m: float = DEFAULT_MAP_HEIGHT_M,
    figsize: Tuple[float, float] = (8.0, 10.0),
    dpi: int = 100,
    **render_kwargs: Any,
) -> np.ndarray:
    """
    Render the shared semantic topological map as an in-memory RGB array.

    ``pts_habitat`` is the agent position in Habitat world coordinates and
    ``yaw`` is the navigation-loop angle used to draw the heading arrow.
    """
    from src.habitat import pos_habitat_to_normal

    pts_h = np.asarray(pts_habitat, dtype=np.float64).reshape(3)
    pts_normal_3d = pos_habitat_to_normal(pts_h)
    cur_voxel_rowcol = planner.habitat2voxel(pts_h)[:2].astype(np.float64)

    _rgb, fig, _ax = build_topdown_visualization_from_planner(
        planner,
        pts_normal_3d,
        cur_voxel_rowcol,
        float(yaw),
        objects=objects,
        snapshots=snapshots,
        frontiers=frontiers,
        max_point=max_point,
        map_height_m=map_height_m,
        figsize=figsize,
        **render_kwargs,
    )
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=int(dpi), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
