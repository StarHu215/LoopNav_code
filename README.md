# LoopNav

**Stop Going Back and Forth: Closed-Loop Global Spatial Memory for Lifelong Object Navigation**

Yuanfeng Hu, Zeyi Liu, Zixuan Chen, Jing Zhou, Keke Huang, and Chunhua Yang  
Central South University

[Overview](#overview) · [Results](#results) · [Code guide](#code-guide)

![LoopNav overview comparing fragmented observations with action-aware global spatial memory](assets/teaser.png)

## Overview

A robot looking for a monitor may leave a desk to explore another room, then turn back to the desk before reaching the doorway. LoopNav uses recent navigation decisions to detect this kind of repeated switching. It keeps a spatial memory across successive object, image, and description goals in the same scene.

This repository contains the **GOAT-Bench simulation evaluator**. The entry point is [run_goatbench_evaluation.py](run_goatbench_evaluation.py).

![LoopNav architecture showing memory consolidation, top-down map synthesis and target selection](assets/Framework.png)

- **Memory updates.** The agent compares a detection with stored objects using semantic, visual, and spatial agreement before merging observations.
- **Spatial reasoning.** A top-down map places object observations, camera snapshots, and exploration frontiers in a common coordinate frame.
- **Target selection.** The vision-language model (VLM) receives recent decisions alongside the current observations. When the oscillation score exceeds a threshold, the planner penalizes candidates that would repeat recent switches.

## Results

By default, the evaluator writes to `results/exp_eval_goatbench/`. Use a new `exp_name` when changing the model, episode set, or configuration. The logger checks existing results for completed subtasks and aggregates matching split files in the same directory.

| Output | Contents |
| --- | --- |
| `log_0.00_1.00_1.log` | Execution log for the example command |
| `success_by_snapshot*.pkl`, `success_by_distance*.pkl` | Success under the snapshot and distance criteria |
| `spl_by_snapshot*.pkl`, `spl_by_distance*.pkl` | Success weighted by path length (SPL) for each criterion |
| `success_by_task*.pkl`, `spl_by_task*.pkl` | Results grouped by task type |
| `n_filtered_snapshots*.json`, `n_total_snapshots*.json`, `n_total_frames*.json` | Snapshot and frame counts |
| `map_visualization.mp4`, `frontier_visualization.mp4` | Per-episode map and frontier videos when visualization is enabled |

## Code guide

| File | Responsibility |
| --- | --- |
| [scene_goatbench.py](src/scene_goatbench.py) | Habitat scene loading, object detection, and memory updates |
| [consistency_gate.py](src/consistency_gate.py) | Semantic, visual, and spatial consistency scores |
| [topdown_map_visualizer.py](src/topdown_map_visualizer.py) | Map rendering for visualization and prompting |
| [tsdf_planner.py](src/tsdf_planner.py) | Frontier extraction and waypoint planning |
| [query_vlm_goatbench.py](src/query_vlm_goatbench.py) | Candidate selection and reranking |
| [action_log.py](src/action_log.py) | Decision history and oscillation scores |
| [logger_goatbench.py](src/logger_goatbench.py) | Episode logging and metric aggregation |
| [concept_graph_default.yaml](cfg/concept_graph_default.yaml) | Object association, filtering, and merging parameters |
