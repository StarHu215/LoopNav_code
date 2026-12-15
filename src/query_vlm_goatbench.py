"""VLM candidate reasoning and LoopNav closed-loop decision control."""

from __future__ import annotations

import logging
import re
from typing import Dict, Optional, Tuple, Union

import numpy as np

from src.action_log import ActionLog, target_identifier
from src.eval_utils_gpt_goatbench import explore_step
from src.scene_goatbench import Scene
from src.topdown_map_visualizer import build_topdown_rgb_array_for_vlm
from src.tsdf_planner import Frontier, SnapShot, TSDFPlanner
from src.utils import resize_image


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text or "").lower()))


def _goal_relevance(label: str, goal_text: str) -> float:
    label_tokens = _tokens(label)
    if not label_tokens:
        return 0.0
    return len(label_tokens & _tokens(goal_text)) / len(label_tokens)


def _confidence(value) -> float:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "item"):
        value = value.item()
    return float(np.clip(float(value), 0.0, 1.0))


def _make_snapshot_choice(
    snapshot: SnapShot, scene: Scene, goal_text: str
) -> Tuple[SnapShot, float]:
    """Ground a snapshot candidate to its best goal-related object."""
    valid_obj_ids = [obj_id for obj_id in snapshot.cluster if obj_id in scene.objects]
    if not valid_obj_ids:
        raise ValueError(f"Snapshot {snapshot.image} contains no current objects")

    def object_utility(obj_id: int) -> float:
        obj = scene.objects[obj_id]
        semantic = _goal_relevance(obj.get("class_name", ""), goal_text)
        return 0.65 * semantic + 0.35 * _confidence(obj.get("conf", 0.0))

    target_obj_id = max(valid_obj_ids, key=object_utility)
    utility = object_utility(target_obj_id)
    choice = SnapShot(
        image=snapshot.image,
        color=snapshot.color,
        obs_point=np.asarray(snapshot.obs_point).copy(),
        full_obj_list={target_obj_id: scene.objects[target_obj_id]["conf"]},
        cluster=[target_obj_id],
    )
    return choice, utility


def _prepare_step(
    subtask_metadata: dict,
    scene: Scene,
    tsdf_planner: TSDFPlanner,
    rgb_egocentric_views: list,
    cfg,
    action_log: Optional[ActionLog],
    pts: Optional[np.ndarray],
    angle: Optional[float],
) -> dict:
    step = {
        "obj_map": {
            obj_id: obj["class_name"] for obj_id, obj in scene.objects.items()
        },
        "snapshot_objects": {},
        "snapshot_imgs": {},
        "use_full_obj_list": cfg.use_full_obj_list,
        "frontier_imgs": [frontier.feature for frontier in tsdf_planner.frontiers],
        "question": subtask_metadata["question"],
        "task_type": subtask_metadata["task_type"],
        "class": subtask_metadata["class"],
        "image": subtask_metadata["image"],
    }

    for rgb_id, snapshot in scene.snapshots.items():
        resized_rgb = resize_image(
            scene.all_observations[rgb_id], cfg.prompt_h, cfg.prompt_w
        )
        step["snapshot_objects"][rgb_id] = snapshot.cluster
        step["snapshot_imgs"][rgb_id] = {"full_img": resized_rgb, "object_crop": []}

        allowed_ids = (
            set(snapshot.full_obj_list.keys())
            if cfg.use_full_obj_list
            else set(snapshot.cluster)
        )
        selected_bbox_indices = [
            index
            for index in range(len(snapshot.visual_prompt))
            if snapshot.visual_prompt[index].data["obj_id"][0] in allowed_ids
        ]
        selected_bboxes = snapshot.visual_prompt[selected_bbox_indices].xyxy.copy()
        selected_obj_ids = [
            snapshot.visual_prompt[index].data["obj_id"][0]
            for index in selected_bbox_indices
        ]
        height, width = scene.all_observations[rgb_id].shape[:2]
        selected_bboxes[:, [0, 2]] *= cfg.prompt_w / width
        selected_bboxes[:, [1, 3]] *= cfg.prompt_h / height
        selected_bboxes = selected_bboxes.astype(int)

        for obj_id, bbox in zip(selected_obj_ids, selected_bboxes):
            step["snapshot_imgs"][rgb_id]["object_crop"].append(
                {
                    "obj_class": step["obj_map"][obj_id],
                    "obj_id": obj_id,
                    "crop": resized_rgb[bbox[1] : bbox[3], bbox[0] : bbox[2]],
                }
            )

    if cfg.egocentric_views:
        step["egocentric_views"] = rgb_egocentric_views
        step["use_egocentric_views"] = True

    if action_log is not None:
        step["action_history_text"] = action_log.format_for_prompt()

    if getattr(cfg, "vlm_topdown_map", False) and pts is not None and angle is not None:
        try:
            topdown = build_topdown_rgb_array_for_vlm(
                tsdf_planner,
                pts,
                float(angle),
                objects=scene.objects,
                snapshots=scene.snapshots,
                frontiers=tsdf_planner.frontiers,
                max_point=tsdf_planner.max_point,
                dpi=int(getattr(cfg, "topdown_vlm_dpi", 100)),
                figsize=tuple(getattr(cfg, "topdown_vlm_figsize", (8.0, 10.0))),
            )
            max_side = int(getattr(cfg, "topdown_vlm_max_side", 720))
            height, width = topdown.shape[:2]
            if max_side > 0 and max(height, width) > max_side:
                scale = max_side / max(height, width)
                topdown = resize_image(
                    topdown,
                    max(1, int(round(height * scale))),
                    max(1, int(round(width * scale))),
                )
            step["topdown_map_rgb"] = topdown
        except Exception as exc:
            logging.warning("Failed to build top-down map for VLM prompt: %s", exc)
    return step


def query_vlm_for_response(
    subtask_metadata: dict,
    scene: Scene,
    tsdf_planner: TSDFPlanner,
    rgb_egocentric_views: list,
    cfg,
    action_log: Optional[ActionLog] = None,
    step: int = 0,
    verbose: bool = False,
    pts: Optional[np.ndarray] = None,
    angle: Optional[float] = None,
) -> Optional[Tuple[Union[SnapShot, Frontier], int, str]]:
    """Select and geometrically ground the next high-level candidate."""
    step_dict = _prepare_step(
        subtask_metadata,
        scene,
        tsdf_planner,
        rgb_egocentric_views,
        cfg,
        action_log,
        pts,
        angle,
    )
    (
        outputs,
        snapshot_id_mapping,
        snapshot_crop_mapping,
        reason,
        n_filtered_snapshots,
        vlm_utilities,
    ) = explore_step(step_dict, cfg, verbose=verbose)
    if outputs is None:
        logging.error("explore_step failed and returned None")
        return None

    try:
        target_type, target_index_text = outputs.split(",")[0].strip().split()
        target_index = int(target_index_text)
    except (ValueError, IndexError):
        logging.error("Invalid VLM output: %s", outputs)
        return None

    chosen: Union[SnapShot, Frontier]
    selected_prompt_key = f"{target_type} {target_index}"
    if target_type == "snapshot":
        if target_index < 0 or target_index >= len(snapshot_id_mapping):
            logging.error("Snapshot index out of range: %s", target_index)
            return None
        scene_snapshot_index = snapshot_id_mapping[target_index]
        scene_snapshot_id = list(scene.snapshots.keys())[scene_snapshot_index]
        scene_snapshot = scene.snapshots[scene_snapshot_id]
        try:
            object_kind, object_index_text = outputs.split(",")[1].strip().split()
            object_index = int(object_index_text)
            if object_kind != "object":
                raise ValueError("second choice is not an object")
            crop_indices = snapshot_crop_mapping[scene_snapshot_id]
            source_crop_index = crop_indices[object_index]
            target_obj_id = step_dict["snapshot_imgs"][scene_snapshot_id][
                "object_crop"
            ][source_crop_index]["obj_id"]
        except (ValueError, IndexError, KeyError) as exc:
            logging.error("Invalid snapshot object output %s: %s", outputs, exc)
            return None
        chosen = SnapShot(
            image=scene_snapshot.image,
            color=scene_snapshot.color,
            obs_point=np.asarray(scene_snapshot.obs_point).copy(),
            full_obj_list={target_obj_id: scene.objects[target_obj_id]["conf"]},
            cluster=[target_obj_id],
        )
    elif target_type == "frontier":
        if target_index < 0 or target_index >= len(tsdf_planner.frontiers):
            logging.error("Frontier index out of range: %s", target_index)
            return None
        chosen = tsdf_planner.frontiers[target_index]
    else:
        logging.error("Unsupported VLM target type: %s", target_type)
        return None

    # Build C_t = C_snap U C_front.  VLM-provided Q values are preferred;
    # semantic confidence/frontier coverage provide a deterministic fallback.
    goal_text = f"{subtask_metadata['question']} {subtask_metadata['class']}"
    candidate_objects: Dict[str, Union[SnapShot, Frontier]] = {}
    candidate_scores = []
    for prompt_index, scene_snapshot_index in enumerate(snapshot_id_mapping):
        snapshot = list(scene.snapshots.values())[scene_snapshot_index]
        try:
            candidate, fallback_utility = _make_snapshot_choice(
                snapshot, scene, goal_text
            )
        except ValueError:
            continue
        candidate_id = target_identifier("snapshot", candidate)
        prompt_key = f"snapshot {prompt_index}"
        utility = float(vlm_utilities.get(prompt_key, fallback_utility))
        candidate_objects[candidate_id] = candidate
        candidate_scores.append(("snapshot", candidate_id, utility))

    frontier_areas = [
        float(np.count_nonzero(frontier.region)) for frontier in tsdf_planner.frontiers
    ]
    max_frontier_area = max(frontier_areas, default=1.0)
    for prompt_index, (frontier, area) in enumerate(
        zip(tsdf_planner.frontiers, frontier_areas)
    ):
        candidate_id = target_identifier("frontier", frontier)
        fallback_utility = float(np.sqrt(area / max_frontier_area))
        prompt_key = f"frontier {prompt_index}"
        utility = float(vlm_utilities.get(prompt_key, fallback_utility))
        candidate_objects[candidate_id] = frontier
        candidate_scores.append(("frontier", candidate_id, utility))

    chosen_type = "snapshot" if isinstance(chosen, SnapShot) else "frontier"
    chosen_id = target_identifier(chosen_type, chosen)
    candidate_objects[chosen_id] = chosen
    if selected_prompt_key not in vlm_utilities:
        candidate_scores = [
            (kind, candidate_id, 1.0 if candidate_id == chosen_id else utility)
            for kind, candidate_id, utility in candidate_scores
        ]

    decision_reason = reason or "VLM candidate selection"
    if action_log is not None:
        state = action_log.oscillation_state()
        logging.info(
            "Oscillation energy before step %d: E_type=%d E_target=%d "
            "rho=%.3f E_osc=%.3f epsilon=%.3f active=%s",
            step,
            state.type_energy,
            state.target_energy,
            state.rho,
            state.total_energy,
            state.threshold,
            state.active,
        )
        if state.active and candidate_scores:
            ranked = action_log.score_candidates(candidate_scores)
            best = ranked[0]
            reranked_choice = candidate_objects.get(best.target_id)
            if reranked_choice is not None:
                chosen = reranked_choice
                decision_reason = (
                    f"{decision_reason} | Eq.(15): Q={best.utility:.3f}, "
                    f"Phi={best.penalty:.3f}, lambda={action_log.oscillation_weight:.3f}, "
                    f"adjusted={best.adjusted_utility:.3f}"
                )
                logging.info(
                    "Oscillation-constrained choice: %s (Q=%.3f Phi=%.3f adjusted=%.3f)",
                    best.target_id,
                    best.utility,
                    best.penalty,
                    best.adjusted_utility,
                )

    logging.info("Next choice: %s; reason: %s", chosen, decision_reason)
    return chosen, n_filtered_snapshots, decision_reason
