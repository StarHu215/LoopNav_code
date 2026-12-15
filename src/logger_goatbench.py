import os
import json
import pickle
from collections import defaultdict
import logging
import numpy as np
import glob
import matplotlib.pyplot as plt
import matplotlib.image
from typing import Union, Optional

import habitat_sim

from src.scene_goatbench import Scene
from src.tsdf_planner import TSDFPlanner, Frontier, SnapShot
from src.video_writer import VideoWriter, fig_to_array
from src.action_log import ActionLog


class Logger:
    def __init__(
        self,
        output_dir,
        start_ratio,
        end_ratio,
        split,
        voxel_size,  # used for calculating the moving distance
    ):
        self.output_dir = output_dir
        self.voxel_size = voxel_size

        if os.path.exists(
            os.path.join(
                output_dir, f"success_by_snapshot_{start_ratio}_{end_ratio}_{split}.pkl"
            )
        ):
            self.success_by_snapshot = pickle.load(
                open(
                    os.path.join(
                        output_dir,
                        f"success_by_snapshot_{start_ratio}_{end_ratio}_{split}.pkl",
                    ),
                    "rb",
                )
            )
        else:
            self.success_by_snapshot = {}  # subtask_id -> success
        if os.path.exists(
            os.path.join(
                output_dir, f"success_by_distance_{start_ratio}_{end_ratio}_{split}.pkl"
            )
        ):
            self.success_by_distance = pickle.load(
                open(
                    os.path.join(
                        output_dir,
                        f"success_by_distance_{start_ratio}_{end_ratio}_{split}.pkl",
                    ),
                    "rb",
                )
            )
        else:
            self.success_by_distance = {}  # subtask id -> success
        if os.path.exists(
            os.path.join(
                output_dir, f"spl_by_snapshot_{start_ratio}_{end_ratio}_{split}.pkl"
            )
        ):
            self.spl_by_snapshot = pickle.load(
                open(
                    os.path.join(
                        output_dir,
                        f"spl_by_snapshot_{start_ratio}_{end_ratio}_{split}.pkl",
                    ),
                    "rb",
                )
            )
        else:
            self.spl_by_snapshot = {}  # subtask id -> spl
        if os.path.exists(
            os.path.join(
                output_dir, f"spl_by_distance_{start_ratio}_{end_ratio}_{split}.pkl"
            )
        ):
            self.spl_by_distance = pickle.load(
                open(
                    os.path.join(
                        output_dir,
                        f"spl_by_distance_{start_ratio}_{end_ratio}_{split}.pkl",
                    ),
                    "rb",
                )
            )
        else:
            self.spl_by_distance = {}  # subtask id -> spl
        if os.path.exists(
            os.path.join(
                output_dir, f"success_by_task_{start_ratio}_{end_ratio}_{split}.pkl"
            )
        ):
            self.success_by_task = pickle.load(
                open(
                    os.path.join(
                        output_dir,
                        f"success_by_task_{start_ratio}_{end_ratio}_{split}.pkl",
                    ),
                    "rb",
                )
            )
        else:
            # success_by_task = {}  # task type -> success
            self.success_by_task = defaultdict(list)
        if os.path.exists(
            os.path.join(
                output_dir, f"spl_by_task_{start_ratio}_{end_ratio}_{split}.pkl"
            )
        ):
            self.spl_by_task = pickle.load(
                open(
                    os.path.join(
                        output_dir, f"spl_by_task_{start_ratio}_{end_ratio}_{split}.pkl"
                    ),
                    "rb",
                )
            )
        else:
            # spl_by_task = {}  # task type -> spl
            self.spl_by_task = defaultdict(list)
        if os.path.exists(
            os.path.join(
                output_dir,
                f"n_filtered_snapshots_{start_ratio}_{end_ratio}_{split}.json",
            )
        ):
            with open(
                os.path.join(
                    output_dir,
                    f"n_filtered_snapshots_{start_ratio}_{end_ratio}_{split}.json",
                ),
                "r",
            ) as f:
                self.n_filtered_snapshots_list = json.load(f)
        else:
            self.n_filtered_snapshots_list = {}
        if os.path.exists(
            os.path.join(
                output_dir, f"n_total_snapshots_{start_ratio}_{end_ratio}_{split}.json"
            )
        ):
            with open(
                os.path.join(
                    output_dir,
                    f"n_total_snapshots_{start_ratio}_{end_ratio}_{split}.json",
                ),
                "r",
            ) as f:
                self.n_total_snapshots_list = json.load(f)
        else:
            self.n_total_snapshots_list = {}
        if os.path.exists(
            os.path.join(
                output_dir, f"n_total_frames_{start_ratio}_{end_ratio}_{split}.json"
            )
        ):
            with open(
                os.path.join(
                    output_dir, f"n_total_frames_{start_ratio}_{end_ratio}_{split}.json"
                ),
                "r",
            ) as f:
                self.n_total_frames_list = json.load(f)
        else:
            self.n_total_frames_list = {}

        self.start_ratio = start_ratio
        self.end_ratio = end_ratio
        self.split = split

        # some sanity check
        assert (
            len(self.success_by_snapshot)
            == len(self.spl_by_snapshot)
            == len(self.success_by_distance)
            == len(self.spl_by_distance)
        ), f"{len(self.success_by_snapshot)} != {len(self.spl_by_snapshot)} != {len(self.success_by_distance)} != {len(self.spl_by_distance)}"
        assert (
            sum([len(task_res) for task_res in self.success_by_task.values()])
            == sum([len(task_res) for task_res in self.spl_by_task.values()])
            == len(self.success_by_snapshot)
        ), f"{sum([len(task_res) for task_res in self.success_by_task.values()])} != {sum([len(task_res) for task_res in self.spl_by_task.values()])} != {len(self.success_by_snapshot)}"

        # logging for episode
        self.episode_dir = None
        self.map_video_writer: Optional[VideoWriter] = None  # Map visualization writer.
        self.frontier_video_writer: Optional[VideoWriter] = None  # Frontier visualization writer.

        # logging for subtask
        self.subtask_object_observe_dir = None
        self.pts_voxels = np.empty((0, 2))
        self.subtask_explore_dist = 0.0

        # Retain the latest visualization data for the combined summary.
        self.last_topdown_fig = None
        self.last_frontier_fig = None
        self.last_subtask_id = None
        self.last_subtask_metadata = None
        self.last_goal_obj_ids_mapping = None
        self.last_tsdf_planner = None
        self.last_max_point_choice = None
        
        # Store one decision-history log for each subtask.
        self.action_logs: dict[str, ActionLog] = {}  # Map subtask IDs to action logs.
        self.current_action_log: Optional[ActionLog] = None
        

    def save_results(self):
        # some sanity check
        assert (
            len(self.success_by_snapshot)
            == len(self.spl_by_snapshot)
            == len(self.success_by_distance)
            == len(self.spl_by_distance)
        ), f"{len(self.success_by_snapshot)} != {len(self.spl_by_snapshot)} != {len(self.success_by_distance)} != {len(self.spl_by_distance)}"
        assert (
            sum([len(task_res) for task_res in self.success_by_task.values()])
            == sum([len(task_res) for task_res in self.spl_by_task.values()])
            == len(self.success_by_snapshot)
        ), f"{sum([len(task_res) for task_res in self.success_by_task.values()])} != {sum([len(task_res) for task_res in self.spl_by_task.values()])} != {len(self.success_by_snapshot)}"

        with open(
            os.path.join(
                self.output_dir,
                f"success_by_snapshot_{self.start_ratio}_{self.end_ratio}_{self.split}.pkl",
            ),
            "wb",
        ) as f:
            pickle.dump(self.success_by_snapshot, f)
        with open(
            os.path.join(
                self.output_dir,
                f"success_by_distance_{self.start_ratio}_{self.end_ratio}_{self.split}.pkl",
            ),
            "wb",
        ) as f:
            pickle.dump(self.success_by_distance, f)
        with open(
            os.path.join(
                self.output_dir,
                f"spl_by_snapshot_{self.start_ratio}_{self.end_ratio}_{self.split}.pkl",
            ),
            "wb",
        ) as f:
            pickle.dump(self.spl_by_snapshot, f)
        with open(
            os.path.join(
                self.output_dir,
                f"spl_by_distance_{self.start_ratio}_{self.end_ratio}_{self.split}.pkl",
            ),
            "wb",
        ) as f:
            pickle.dump(self.spl_by_distance, f)
        with open(
            os.path.join(
                self.output_dir,
                f"success_by_task_{self.start_ratio}_{self.end_ratio}_{self.split}.pkl",
            ),
            "wb",
        ) as f:
            pickle.dump(self.success_by_task, f)
        with open(
            os.path.join(
                self.output_dir,
                f"spl_by_task_{self.start_ratio}_{self.end_ratio}_{self.split}.pkl",
            ),
            "wb",
        ) as f:
            pickle.dump(self.spl_by_task, f)
        with open(
            os.path.join(
                self.output_dir,
                f"n_filtered_snapshots_{self.start_ratio}_{self.end_ratio}_{self.split}.json",
            ),
            "w",
        ) as f:
            json.dump(self.n_filtered_snapshots_list, f, indent=4)
        with open(
            os.path.join(
                self.output_dir,
                f"n_total_snapshots_{self.start_ratio}_{self.end_ratio}_{self.split}.json",
            ),
            "w",
        ) as f:
            json.dump(self.n_total_snapshots_list, f, indent=4)
        with open(
            os.path.join(
                self.output_dir,
                f"n_total_frames_{self.start_ratio}_{self.end_ratio}_{self.split}.json",
            ),
            "w",
        ) as f:
            json.dump(self.n_total_frames_list, f, indent=4)

    def aggregate_results(self):
        # aggregate the results into a single file
        filenames_to_merge = [
            "success_by_snapshot",
            "spl_by_snapshot",
            "success_by_distance",
            "spl_by_distance",
        ]
        for filename in filenames_to_merge:
            all_results = {}
            all_results_paths = glob.glob(
                os.path.join(self.output_dir, f"{filename}_*.pkl")
            )
            for results_path in all_results_paths:
                with open(results_path, "rb") as f:
                    all_results.update(pickle.load(f))
            logging.info(
                f"Total {filename} results: {100 * np.mean(list(all_results.values())):.2f}, len: {len(all_results)}"
            )
            with open(os.path.join(self.output_dir, f"{filename}.pkl"), "wb") as f:
                pickle.dump(all_results, f)
        filenames_to_merge = ["success_by_task", "spl_by_task"]
        for filename in filenames_to_merge:
            all_results = {}
            all_results_paths = glob.glob(
                os.path.join(self.output_dir, f"{filename}_*.pkl")
            )
            for results_path in all_results_paths:
                with open(results_path, "rb") as f:
                    separate_stat = pickle.load(f)
                    for task_name, task_res in separate_stat.items():
                        if task_name not in all_results:
                            all_results[task_name] = []
                        all_results[task_name] += task_res
            for task_name, task_res in all_results.items():
                logging.info(
                    f"Total {filename} results for {task_name}: {100 * np.mean(task_res):.2f}, len: {len(task_res)}"
                )
            with open(os.path.join(self.output_dir, f"{filename}.pkl"), "wb") as f:
                pickle.dump(all_results, f)

        n_filtered_snapshots_list = {}
        all_n_filtered_snapshots_list_paths = glob.glob(
            os.path.join(self.output_dir, "n_filtered_snapshots_*.json")
        )
        for n_filtered_snapshots_list_path in all_n_filtered_snapshots_list_paths:
            with open(n_filtered_snapshots_list_path, "r") as f:
                n_filtered_snapshots_list.update(json.load(f))

        with open(os.path.join(self.output_dir, "n_filtered_snapshots.json"), "w") as f:
            json.dump(n_filtered_snapshots_list, f, indent=4)
        logging.info(
            f"Average number of filtered snapshots: {np.mean(list(n_filtered_snapshots_list.values()))}"
        )

        n_total_snapshots_list = {}
        all_n_total_snapshots_list_paths = glob.glob(
            os.path.join(self.output_dir, "n_total_snapshots_*.json")
        )
        for n_total_snapshots_list_path in all_n_total_snapshots_list_paths:
            with open(n_total_snapshots_list_path, "r") as f:
                n_total_snapshots_list.update(json.load(f))

        with open(os.path.join(self.output_dir, "n_total_snapshots.json"), "w") as f:
            json.dump(n_total_snapshots_list, f, indent=4)
        logging.info(
            f"Average number of total snapshots: {np.mean(list(n_total_snapshots_list.values()))}"
        )

        n_total_frames_list = {}
        all_n_total_frames_list_paths = glob.glob(
            os.path.join(self.output_dir, "n_total_frames_*.json")
        )
        for n_total_frames_list_path in all_n_total_frames_list_paths:
            with open(n_total_frames_list_path, "r") as f:
                n_total_frames_list.update(json.load(f))

        with open(os.path.join(self.output_dir, "n_total_frames.json"), "w") as f:
            json.dump(n_total_frames_list, f, indent=4)
        logging.info(
            f"Average number of total frames: {np.mean(list(n_total_frames_list.values()))}"
        )

    def log_subtask_result(
        self,
        success_by_snapshot: bool,
        success_by_distance: bool,
        subtask_id: str,
        gt_subtask_explore_dist: float,
        goal_type: str,
        n_filtered_snapshots,
        n_total_snapshots,
        n_total_frames,
        subtask_metadata: Optional[dict] = None,
        tsdf_planner: Optional[TSDFPlanner] = None,
        max_point_choice: Optional[Union[SnapShot, Frontier]] = None,
        goal_obj_ids_mapping: Optional[dict] = None,
    ):
        if success_by_snapshot:
            self.success_by_snapshot[subtask_id] = 1.0
        else:
            self.success_by_snapshot[subtask_id] = 0.0
        if success_by_distance:
            self.success_by_distance[subtask_id] = 1.0
        else:
            self.success_by_distance[subtask_id] = 0.0

        # calculate the SPL
        self.spl_by_snapshot[subtask_id] = (
            self.success_by_snapshot[subtask_id]
            * gt_subtask_explore_dist
            / max(gt_subtask_explore_dist, self.subtask_explore_dist)
        )
        self.spl_by_distance[subtask_id] = (
            self.success_by_distance[subtask_id]
            * gt_subtask_explore_dist
            / max(gt_subtask_explore_dist, self.subtask_explore_dist)
        )

        self.success_by_task[goal_type].append(self.success_by_distance[subtask_id])
        self.spl_by_task[goal_type].append(self.spl_by_distance[subtask_id])

        logging.info(
            f"Subtask {subtask_id} finished, {self.subtask_explore_dist} length"
        )
        logging.info(
            f"Subtask spl by snapshot: {self.spl_by_snapshot[subtask_id]}, spl by distance: {self.spl_by_distance[subtask_id]}"
        )

        logging.info(
            f"Success rate by snapshot: {100 * np.mean(np.asarray(list(self.success_by_snapshot.values()))):.2f}"
        )
        logging.info(
            f"Success rate by distance: {100 * np.mean(np.asarray(list(self.success_by_distance.values()))):.2f}"
        )
        logging.info(
            f"SPL by snapshot: {100 * np.mean(np.asarray(list(self.spl_by_snapshot.values()))):.2f}"
        )
        logging.info(
            f"SPL by distance: {100 * np.mean(np.asarray(list(self.spl_by_distance.values()))):.2f}"
        )

        for task_name, success_list in self.success_by_task.items():
            logging.info(
                f"Success rate for {task_name}: {100 * np.mean(np.asarray(success_list)):.2f}"
            )
        for task_name, spl_list in self.spl_by_task.items():
            logging.info(
                f"SPL for {task_name}: {100 * np.mean(np.asarray(spl_list)):.2f}"
            )

        logging.info(
            f"Filtered snapshots/Total snapshots/Total frames: {n_filtered_snapshots}/{n_total_snapshots}/{n_total_frames}"
        )
        # save the number of snapshots
        self.n_filtered_snapshots_list[subtask_id] = n_filtered_snapshots
        self.n_total_snapshots_list[subtask_id] = n_total_snapshots
        self.n_total_frames_list[subtask_id] = n_total_frames

        # Generate a combined visualization summary when data is available.
        if self.episode_dir is not None:
            try:
                # Prefer explicit arguments and fall back to retained data.
                final_subtask_metadata = subtask_metadata if subtask_metadata is not None else (
                    self.last_subtask_metadata if hasattr(self, 'last_subtask_metadata') else None
                )
                final_tsdf_planner = tsdf_planner if tsdf_planner is not None else (
                    self.last_tsdf_planner if hasattr(self, 'last_tsdf_planner') else None
                )
                final_max_point_choice = max_point_choice if max_point_choice is not None else (
                    self.last_max_point_choice if hasattr(self, 'last_max_point_choice') else None
                )
                final_goal_obj_ids_mapping = goal_obj_ids_mapping if goal_obj_ids_mapping is not None else (
                    self.last_goal_obj_ids_mapping if hasattr(self, 'last_goal_obj_ids_mapping') else None
                )
                
                if (final_subtask_metadata is not None and final_tsdf_planner is not None and
                    final_max_point_choice is not None and final_goal_obj_ids_mapping is not None):
                    self.save_combined_subtask_summary(
                        subtask_id=subtask_id,
                        subtask_metadata=final_subtask_metadata,
                        success_by_snapshot=success_by_snapshot,
                        success_by_distance=success_by_distance,
                        tsdf_planner=final_tsdf_planner,
                        max_point_choice=final_max_point_choice,
                        goal_obj_ids_mapping=final_goal_obj_ids_mapping,
                    )
            except Exception as e:
                logging.warning(f"Failed to create combined visualization: {e}")

        # clear the subtask logging
        self.subtask_object_observe_dir = None
        self.pts_voxels = np.empty((0, 2))
        self.subtask_explore_dist = 0.0
        
        # Clear retained visualization data.
        self.last_topdown_fig = None
        self.last_frontier_fig = None
        self.last_subtask_id = None
        self.last_subtask_metadata = None
        self.last_goal_obj_ids_mapping = None
        self.last_tsdf_planner = None
        self.last_max_point_choice = None
        
        # Clear the active log while retaining it for historical lookup.
        self.current_action_log = None

    def log_decision(
        self,
        step: int,
        action_type: str,
        target_object: Union[SnapShot, Frontier],
        reason: Optional[str] = None,
    ) -> None:
        """
        Record one high-level decision in the active action log.
        
        Args:
            step: Current navigation step.
            action_type: Either ``snapshot`` or ``frontier``.
            target_object: Selected navigation target.
            reason: Decision rationale returned by the model.
        """
        if self.current_action_log is not None:
            self.current_action_log.add_action(
                step=step,
                action_type=action_type,
                target_object=target_object,
                reason=reason,
            )
        else:
            logging.warning("No active ActionLog, decision not logged")

    def get_action_log(self, subtask_id: Optional[str] = None) -> Optional[ActionLog]:
        """
        Return a subtask action log or the active log when no ID is supplied.
        
        Args:
            subtask_id: Optional subtask identifier.
            
        Returns:
            The requested action log, or ``None`` when it does not exist.
        """
        if subtask_id is None:
            return self.current_action_log
        return self.action_logs.get(subtask_id)

    def init_episode(
        self,
        episode_id,
    ):
        self.episode_dir = os.path.join(self.output_dir, episode_id)
        eps_frontier_dir = os.path.join(self.episode_dir, "frontier")
        eps_snapshot_dir = os.path.join(self.episode_dir, "snapshot")

        os.makedirs(self.episode_dir, exist_ok=True)
        os.makedirs(eps_frontier_dir, exist_ok=True)
        os.makedirs(eps_snapshot_dir, exist_ok=True)
        
        # Initialize video writers.
        map_video_path = os.path.join(self.episode_dir, "map_visualization.mp4")
        frontier_video_path = os.path.join(self.episode_dir, "frontier_visualization.mp4")
        self.map_video_writer = VideoWriter(map_video_path, fps=5)  # Map video at 5 FPS.
        self.frontier_video_writer = VideoWriter(
            frontier_video_path, fps=5
        )  # Frontier video at 5 FPS.

        return self.episode_dir, eps_frontier_dir, eps_snapshot_dir
    
    def close_episode(self):
        """Close the episode and release video-writer resources."""
        if self.map_video_writer is not None:
            self.map_video_writer.release()
            self.map_video_writer = None
        if self.frontier_video_writer is not None:
            self.frontier_video_writer.release()
            self.frontier_video_writer = None

    def init_subtask(
        self,
        subtask_id,
        goal_type,
        subtask_goal,
        pts,
        scene: Scene,  # used to get image goal observation and use its pathfinder
        tsdf_planner: TSDFPlanner,
    ):
        # determine the navigation goals
        goal_category = subtask_goal[0]["object_category"]
        goal_obj_ids = [x["object_id"] for x in subtask_goal]
        goal_obj_ids = [int(x.split("_")[-1]) for x in goal_obj_ids]
        if goal_type != "object":
            assert len(goal_obj_ids) == 1, f"{len(goal_obj_ids)} != 1"

        goal_positions = [x["position"] for x in subtask_goal]
        goal_positions_voxel = [tsdf_planner.habitat2voxel(p) for p in goal_positions]

        viewpoints = [
            view_point["agent_state"]["position"]
            for goal in subtask_goal
            for view_point in goal["view_points"]
        ]
        # get the shortest distance from current position to the viewpoints
        all_distances = []
        for viewpoint in viewpoints:
            path = habitat_sim.ShortestPath()
            path.requested_start = pts
            path.requested_end = viewpoint
            found_path = scene.pathfinder.find_path(path)
            if not found_path:
                all_distances.append(np.inf)
            else:
                all_distances.append(path.geodesic_distance)
        gt_subtask_explore_dist = min(all_distances) + 1e-6

        self.subtask_object_observe_dir = os.path.join(
            self.output_dir, subtask_id, "object_observations"
        )
        if os.path.exists(self.subtask_object_observe_dir):
            os.system(f"rm -r {self.subtask_object_observe_dir}")
        os.makedirs(self.subtask_object_observe_dir, exist_ok=False)

        # Prepare metadata for the subtask
        subtask_metadata = {
            "question_id": subtask_id,
            "question": None,
            "image": None,
            "answer": goal_category,
            "goal_obj_ids": goal_obj_ids,  # this is a list of obj id, since for object class type, there will be multiple target objects
            "class": goal_category,
            "goal_positions_voxel": goal_positions_voxel,  # also a list of positions for possible multiple objects
            "task_type": goal_type,
            "viewpoints": viewpoints,
            "gt_subtask_explore_dist": gt_subtask_explore_dist,
        }
        # format question according to the goal type
        if goal_type == "object":
            subtask_metadata["question"] = f"Can you find the {goal_category}?"
        elif goal_type == "description":
            subtask_metadata["question"] = (
                f"Could you find the object exactly described as the '{subtask_goal[0]['lang_desc']}'?"
            )
        else:
            subtask_metadata["question"] = (
                f"Could you find the exact object captured at the center of the following image? You need to pay attention to the environment and find the exact object."
            )
            view_pos_dict = subtask_goal[0]["view_points"][0]["agent_state"]
            obs, _ = scene.get_observation(
                pts=view_pos_dict["position"], rotation=view_pos_dict["rotation"]
            )
            plt.imsave(
                os.path.join(self.output_dir, subtask_id, "image_goal.png"),
                obs["color_sensor"],
            )
            subtask_metadata["image"] = f"{self.output_dir}/{subtask_id}/image_goal.png"

        self.pts_voxels = np.empty((0, 2))
        self.pts_voxels = np.vstack(
            [self.pts_voxels, tsdf_planner.habitat2voxel(pts)[:2]]
        )
        self.subtask_explore_dist = 0.0
        
        # Initialize the sliding action memory with the paper-aligned
        # oscillation parameters from the evaluation configuration.
        oscillation_cfg = getattr(
            getattr(scene.cfg, "loopnav", None), "oscillation", None
        )
        self.current_action_log = ActionLog(
            subtask_id=subtask_id,
            max_history=int(getattr(oscillation_cfg, "history_window", 5)),
            rho=float(getattr(oscillation_cfg, "rho", 1.0)),
            energy_threshold=float(
                getattr(oscillation_cfg, "energy_threshold", 5.0)
            ),
            oscillation_weight=float(
                getattr(oscillation_cfg, "penalty_weight", 0.35)
            ),
        )
        self.action_logs[subtask_id] = self.current_action_log
        logging.info(f"Initialized ActionLog for subtask {subtask_id}")

        return subtask_metadata

    def log_step(self, pts_voxel):
        self.pts_voxels = np.vstack([self.pts_voxels, pts_voxel])
        self.subtask_explore_dist += (
            np.linalg.norm(self.pts_voxels[-1] - self.pts_voxels[-2]) * self.voxel_size
        )

    def save_topdown_visualization(
        self, global_step, subtask_id, subtask_metadata, goal_obj_ids_mapping, fig
    ):
        assert self.episode_dir is not None
        visualization_path = os.path.join(self.episode_dir, "visualization")
        os.makedirs(visualization_path, exist_ok=True)

        ax1 = fig.axes[0]
        
        # Smooth and emphasize the trajectory for clearer visualization.
        if len(self.pts_voxels) > 1:
            # Interpolate the trajectory to produce a smoother path.
            from scipy.interpolate import interp1d
            
            path_x = self.pts_voxels[:, 1]
            path_y = self.pts_voxels[:, 0]
            
            # Compute cumulative distance for interpolation.
            distances = np.zeros(len(path_x))
            for i in range(1, len(path_x)):
                distances[i] = distances[i-1] + np.linalg.norm(
                    [path_x[i] - path_x[i-1], path_y[i] - path_y[i-1]]
                )
            
            # Interpolate only when the path contains multiple points.
            if len(path_x) > 2 and distances[-1] > 0:
                # Create a denser set of interpolation points.
                num_interp_points = max(50, int(distances[-1] * 2))
                interp_distances = np.linspace(0, distances[-1], num_interp_points)
                
                # Prefer cubic-spline interpolation.
                try:
                    f_x = interp1d(distances, path_x, kind='cubic', bounds_error=False, fill_value='extrapolate')
                    f_y = interp1d(distances, path_y, kind='cubic', bounds_error=False, fill_value='extrapolate')
                    smooth_x = f_x(interp_distances)
                    smooth_y = f_y(interp_distances)
                except:
                    # Fall back to linear interpolation if the spline fails.
                    f_x = interp1d(distances, path_x, kind='linear', bounds_error=False, fill_value='extrapolate')
                    f_y = interp1d(distances, path_y, kind='linear', bounds_error=False, fill_value='extrapolate')
                    smooth_x = f_x(interp_distances)
                    smooth_y = f_y(interp_distances)
            else:
                smooth_x = path_x
                smooth_y = path_y
            
            # Draw a shadow to improve trajectory contrast.
            ax1.plot(
                smooth_x, smooth_y, 
                linewidth=6, color="black", alpha=0.4, zorder=1
            )
            
            # Draw the main trajectory with a blue-to-yellow gradient.
            colors = plt.cm.viridis(np.linspace(0, 1, len(smooth_x)-1))
            
            # Draw individual segments to create the color gradient.
            for i in range(len(smooth_x)-1):
                ax1.plot(
                    [smooth_x[i], smooth_x[i+1]], 
                    [smooth_y[i], smooth_y[i+1]], 
                    linewidth=4, color=colors[i], alpha=0.9, zorder=2
                )
            
            # Draw a prominent start point.
                ax1.scatter(
                self.pts_voxels[0, 1], self.pts_voxels[0, 0], 
                color="green", s=200, marker="o", 
                edgecolors="darkgreen", linewidths=2, zorder=4,
                label="Start"
        )
            
            # Draw the current point when available.
            if len(self.pts_voxels) > 0:
                ax1.scatter(
                    self.pts_voxels[-1, 1], self.pts_voxels[-1, 0], 
                    color="red", s=250, marker="*", 
                    edgecolors="darkred", linewidths=2, zorder=5,
                    label="Current"
                )

        # add target object bbox
        for goal_id, goal_pos_voxel in zip(
            subtask_metadata["goal_obj_ids"], subtask_metadata["goal_positions_voxel"]
        ):
            color = "green" if len(goal_obj_ids_mapping[goal_id]) > 0 else "red"
            ax1.scatter(goal_pos_voxel[1], goal_pos_voxel[0], color=color, s=120)

        fig.tight_layout()
        
        # Retain the latest top-down view for the combined summary.
        self.last_topdown_fig = fig
        self.last_subtask_id = subtask_id
        self.last_subtask_metadata = subtask_metadata
        self.last_goal_obj_ids_mapping = goal_obj_ids_mapping
        
        # Preserve the existing image-output behavior.
        image_path = os.path.join(visualization_path, f"{global_step}_{subtask_id}.png")
        plt.savefig(image_path)
        
        # Write visualization frames to the map video.
        if self.map_video_writer is not None:
            try:
                # Write the current frame as a keyframe.
                self.map_video_writer.write_frame_from_fig(fig)
            except Exception as e:
                logging.warning(f"Failed to write frame to video: {e}")
        
        plt.close()

    def save_frontier_visualization(
        self,
        global_step,
        subtask_id,
        tsdf_planner: TSDFPlanner,
        max_point_choice: Union[SnapShot, Frontier],
        global_caption,
    ):
        assert self.episode_dir is not None
        frontier_video_path = os.path.join(self.episode_dir, "frontier_video")
        episode_frontier_dir = os.path.join(self.episode_dir, "frontier")
        episode_snapshot_dir = os.path.join(self.episode_dir, "snapshot")
        os.makedirs(frontier_video_path, exist_ok=True)
        num_images = len(tsdf_planner.frontiers)
        if type(max_point_choice) == SnapShot:
            num_images += 1
        side_length = int(np.sqrt(num_images)) + 1
        side_length = max(2, side_length)
        fig, axs = plt.subplots(side_length, side_length, figsize=(20, 20))
        for h_idx in range(side_length):
            for w_idx in range(side_length):
                axs[h_idx, w_idx].axis("off")
                i = h_idx * side_length + w_idx
                if (i < num_images - 1) or (
                    i < num_images and type(max_point_choice) == Frontier
                ):
                    img_path = os.path.join(
                        episode_frontier_dir, tsdf_planner.frontiers[i].image
                    )
                    img = matplotlib.image.imread(img_path)
                    axs[h_idx, w_idx].imshow(img)
                    if (
                        type(max_point_choice) == Frontier
                        and max_point_choice.image == tsdf_planner.frontiers[i].image
                    ):
                        axs[h_idx, w_idx].set_title("Chosen")
                elif i == num_images - 1 and type(max_point_choice) == SnapShot:
                    img_path = os.path.join(
                        episode_snapshot_dir, max_point_choice.image
                    )
                    img = matplotlib.image.imread(img_path)
                    axs[h_idx, w_idx].imshow(img)
                    axs[h_idx, w_idx].set_title("Snapshot Chosen")
        fig.suptitle(global_caption, fontsize=16)
        plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
        
        # Retain the latest frontier view for the combined summary.
        self.last_frontier_fig = fig
        self.last_tsdf_planner = tsdf_planner
        self.last_max_point_choice = max_point_choice
        
        # Save the existing grid visualization of all frontiers.
        image_path = os.path.join(frontier_video_path, f"{global_step}_{subtask_id}.png")
        plt.savefig(image_path)
        
        # Write only the selected frontier or snapshot to the video.
        if self.frontier_video_writer is not None:
            try:
                # Create a figure containing only the selected candidate.
                video_fig, video_ax = plt.subplots(1, 1, figsize=(10, 10))
                video_ax.axis("off")
                
                # Display the image associated with the selected candidate type.
                if type(max_point_choice) == SnapShot:
                    # Display the selected snapshot image.
                    img_path = os.path.join(episode_snapshot_dir, max_point_choice.image)
                    if os.path.exists(img_path):
                        img = matplotlib.image.imread(img_path)
                        video_ax.imshow(img)
                        video_ax.set_title("Chosen Snapshot", fontsize=16, fontweight='bold')
                    else:
                        video_ax.text(0.5, 0.5, 'Snapshot image not found', 
                                     ha='center', va='center', fontsize=14,
                                     transform=video_ax.transAxes)
                elif type(max_point_choice) == Frontier:
                    # Display the selected frontier image.
                    img_path = os.path.join(episode_frontier_dir, max_point_choice.image)
                    if os.path.exists(img_path):
                        img = matplotlib.image.imread(img_path)
                        video_ax.imshow(img)
                        video_ax.set_title("Chosen Frontier", fontsize=16, fontweight='bold')
                    else:
                        video_ax.text(0.5, 0.5, 'Frontier image not found', 
                                     ha='center', va='center', fontsize=14,
                                     transform=video_ax.transAxes)
                else:
                    video_ax.text(0.5, 0.5, 'No choice available', 
                                 ha='center', va='center', fontsize=14,
                                 transform=video_ax.transAxes)
                
                video_fig.suptitle(global_caption, fontsize=14)
                plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
                
                # Write the selected-candidate frame.
                self.frontier_video_writer.write_frame_from_fig(video_fig)
                plt.close(video_fig)
            except Exception as e:
                logging.warning(f"Failed to write frontier frame to video: {e}")
        
        plt.close(fig)

    def save_combined_subtask_summary(
        self,
        subtask_id: str,
        subtask_metadata: dict,
        success_by_snapshot: bool,
        success_by_distance: bool,
        tsdf_planner: TSDFPlanner,
        max_point_choice: Union[SnapShot, Frontier],
        goal_obj_ids_mapping: dict,
    ):
        """Combine top-down and candidate views with the subtask result."""
        assert self.episode_dir is not None
        
        # Create the combined-visualization directory.
        combined_viz_path = os.path.join(self.episode_dir, "combined_visualization")
        os.makedirs(combined_viz_path, exist_ok=True)
        
        # Load the latest top-down view and selected snapshot.
        visualization_path = os.path.join(self.episode_dir, "visualization")
        episode_snapshot_dir = os.path.join(self.episode_dir, "snapshot")
        
        # Locate the latest top-down image.
        topdown_images = sorted(glob.glob(os.path.join(visualization_path, f"*_{subtask_id}.png")))
        
        if len(topdown_images) == 0:
            logging.warning(f"Cannot find topdown visualization images for subtask {subtask_id}")
            return
        
        last_topdown_img_path = topdown_images[-1]
        
        # Resolve the selected snapshot image path.
        chosen_snapshot_img_path = None
        if type(max_point_choice) == SnapShot:
            # Use the snapshot image directly when a snapshot was selected.
            chosen_snapshot_img_path = os.path.join(episode_snapshot_dir, max_point_choice.image)
            if not os.path.exists(chosen_snapshot_img_path):
                logging.warning(f"Cannot find chosen snapshot image: {chosen_snapshot_img_path}")
                return
        else:
            # Do not show a snapshot when a frontier was selected.
            logging.info(f"Subtask {subtask_id} chose a Frontier, not a Snapshot, skipping snapshot display")
            # Leave the panel empty and display a short placeholder message.
            chosen_snapshot_img_path = None
        
        # Create a large combined figure with more space for images.
        fig = plt.figure(figsize=(30, 18))
        # Allocate 75 percent of the height to images with a 3:1 row ratio.
        gs = fig.add_gridspec(2, 2, hspace=0.2, wspace=0.2, 
                              height_ratios=[3, 1], width_ratios=[1, 1])
        
        # Place the top-down view in the upper-left panel.
        ax1 = fig.add_subplot(gs[0, 0])
        topdown_img = matplotlib.image.imread(last_topdown_img_path)
        ax1.imshow(topdown_img)
        ax1.axis('off')
        ax1.set_title('Top-Down View', fontsize=15, fontweight='bold')
        
        # Place the selected snapshot in the upper-right panel.
        ax2 = fig.add_subplot(gs[0, 1])
        if chosen_snapshot_img_path is not None and os.path.exists(chosen_snapshot_img_path):
            snapshot_img = matplotlib.image.imread(chosen_snapshot_img_path)
            ax2.imshow(snapshot_img)
            ax2.axis('off')
            ax2.set_title('Chosen Snapshot', fontsize=15, fontweight='bold')
        else:
            # Show a message when no snapshot image is available.
            ax2.text(0.5, 0.5, 'No Snapshot Selected', 
                    ha='center', va='center', fontsize=16,
                    transform=ax2.transAxes)
            ax2.axis('off')
            ax2.set_title('Chosen Snapshot', fontsize=18, fontweight='bold')
        
        # Use the bottom row for status and result details.
        ax3 = fig.add_subplot(gs[1, :])
        ax3.axis('off')
        
        # Select the status text and background color.
        overall_success = success_by_snapshot or success_by_distance
        if overall_success:
            status_text = "✓ SUBTASK SUCCESS"
            status_color = "green"
            bg_color = "#d4edda"  # Light green background.
        else:
            status_text = "✗ SUBTASK FAILED"
            status_color = "red"
            bg_color = "#f8d7da"  # Light red background.
        
        # Add the status panel.
        ax3.add_patch(plt.Rectangle((0.05, 0.7), 0.9, 0.25, 
                                    facecolor=bg_color, edgecolor=status_color, 
                                    linewidth=3, transform=ax3.transAxes))
        
        # Add the status heading.
        ax3.text(0.5, 0.82, status_text, 
                ha='center', va='center', fontsize=24, fontweight='bold',
                color=status_color, transform=ax3.transAxes)
        
        # Add detailed subtask metrics.
        info_text = f"""
ID: {subtask_id}
Question: {subtask_metadata.get('question', 'N/A')}
task_type: {subtask_metadata.get('task_type', 'N/A')}
class: {subtask_metadata.get('class', 'N/A')}

state:
  • snapshot: {'✓ success' if success_by_snapshot else '✗ failed'}
  • distance: {'✓ success' if success_by_distance else '✗ failed'}

statistics:
  • distance: {self.subtask_explore_dist:.2f} m
  • shortest distance: {subtask_metadata.get('gt_subtask_explore_dist', 0):.2f} m
  • SPL (snapshot): {self.spl_by_snapshot.get(subtask_id, 0):.3f}
  • SPL (distance): {self.spl_by_distance.get(subtask_id, 0):.3f}
        """
        
        ax3.text(0.5, 0.35, info_text, 
                ha='center', va='top', fontsize=16,
                transform=ax3.transAxes, family='monospace')
        
        # Save the combined visualization.
        output_path = os.path.join(combined_viz_path, f"{subtask_id}_summary.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        logging.info(f"Saved combined visualization to {output_path}")
