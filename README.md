# LoopNav

**Stop Going Back and Forth: Closed-Loop Global Spatial Memory for Lifelong Object Navigation**

Yuanfeng Hu, Zeyi Liu, Zixuan Chen, Jing Zhou, Keke Huang, and Chunhua Yang  
Central South University

[Overview](#overview) · [Setup](#setup) · [Evaluation](#evaluation) · [Results](#results) · [Code guide](#code-guide)

![LoopNav overview comparing fragmented observations with action-aware global spatial memory](assets/teaser.png)

## Overview

A robot looking for a monitor may leave a desk to explore another room, then turn back to the desk before reaching the doorway. LoopNav uses recent navigation decisions to detect this kind of repeated switching. It keeps a spatial memory across successive object, image, and description goals in the same scene.

This repository contains the **GOAT-Bench simulation evaluator**. The entry point is [run_goatbench_evaluation.py](run_goatbench_evaluation.py).

![LoopNav architecture showing memory consolidation, top-down map synthesis and target selection](assets/Framework.png)

- **Memory updates.** The agent compares a detection with stored objects using semantic, visual, and spatial agreement before merging observations.
- **Spatial reasoning.** A top-down map places object observations, camera snapshots, and exploration frontiers in a common coordinate frame.
- **Target selection.** The vision-language model (VLM) receives recent decisions alongside the current observations. When the oscillation score exceeds a threshold, the planner penalizes candidates that would repeat recent switches.

## Setup

Run the commands below from the repository root in a Linux environment. The evaluator uses shell commands such as `cp` and `rm`. A GPU is recommended for perception.

### 1. Prepare the Python environment

Install compatible builds of Habitat-Sim, PyTorch and PyTorch3D (including pytorch3d.ops.box3d_overlap for the default overlap matching path) for your system. The following packages cover the main Python imports in the evaluation path. This is an unpinned starting point. The repository does not include a tested environment lockfile.

```bash
python -m pip install numpy scipy matplotlib pillow opencv-python \
  omegaconf numpy-quaternion numba scikit-image scikit-learn statsmodels \
  HiPart treelib open3d faiss-cpu supervision ultralytics open-clip-torch openai
```

Check the command-line options, then test the runtime imports separately. The help command alone does not load the simulator.

```bash
python run_goatbench_evaluation.py --help
python -c "import run_goatbench_evaluation; from pytorch3d.ops import box3d_overlap"
```

### 2. Prepare HM3D and GOAT-Bench

The default paths in [cfg/eval_goatbench.yaml](cfg/eval_goatbench.yaml) expect the following layout. Obtain the datasets, semantic annotations, navigation meshes, and ScanNet200 class list separately.

```text
data/
├── hm3d_annotated_basis.scene_dataset_config.json
├── scannet200_classes.txt
├── hm3d/
│   ├── train/
│   └── val/
│       └── <scene-id>/
│           ├── <scene-hash>.basis.glb
│           ├── <scene-hash>.basis.navmesh
│           ├── <scene-hash>.semantic.glb
│           └── <scene-hash>.semantic.txt
└── goat_bench/
    └── val_unseen/
        └── content/
            └── <scene-hash>.json
```

The loader lists both `train/` and `val/`. It uses the numeric prefix of each scene ID to select the split. Keep only uncompressed scene JSON files in `content/`. The evaluator opens every file in that directory and expects `episodes` and `goals` in each one.

If your datasets live elsewhere, edit `scene_dataset_config_path`, `scene_data_path`, and `test_data_dir` in the YAML file. The ScanNet200 list is read separately from `data/scannet200_classes.txt` by [general_utils.py](src/conceptgraph/utils/general_utils.py).

### 3. Configure the models

| Component | Default | Configuration |
| --- | --- | --- |
| Object detection | YOLO-World | `yolo_model_name: yolov8x-world.pt` |
| Segmentation | SAM | `sam_model_name: sam_l.pt` |
| Image and text embeddings | OpenCLIP ViT-B-32 | `laion2b_s34b_b79k` in the evaluator |
| Navigation decisions | Qwen3-VL-8B-Instruct | OpenAI-compatible multimodal chat endpoint |

Make the model weights available locally or through the corresponding model loaders. The evaluator connects to a running VLM service. It does not launch one.

[src/const.py](src/const.py) reads the endpoint and API key from the environment. The defaults are `http://localhost:8000/v1` and `EMPTY` for a local service without authentication. Set `LOOPNAV_VLM_URL` to your service URL and supply `LOOPNAV_VLM_KEY` through your environment if authentication is required. Keep credentials out of Git.

Set `LOOPNAV_VLM_MODEL` to the model identifier exposed by your server (default `Qwen/Qwen3-VL-8B-Instruct`). The endpoint must accept image inputs. Camera views and map images are sent to this endpoint during evaluation.

## Offline checks

Run `python test_offline.py` with NumPy and Pillow installed. These tests use simulated VLM responses. They do not start Habitat or evaluate navigation performance.

## Evaluation

Run the first episode of every scene in the configured directory.

```bash
python run_goatbench_evaluation.py \
  --cfg_file cfg/eval_goatbench.yaml \
  --start_ratio 0.0 --end_ratio 1.0 --split 1
```

**One invocation selects at most one episode per scene.** For a quick test, point `test_data_dir` at a directory containing one scene JSON file and run the command above.

| Argument | Meaning |
| --- | --- |
| `-cf`, `--cfg_file` | Path to the evaluation YAML. Supply it explicitly. |
| `--start_ratio` | Inclusive start of the shuffled scene list, as a fraction. |
| `--end_ratio` | Exclusive end of the shuffled scene list, as a fraction. |
| `--split` | One-based episode index within each selected scene. Scenes with fewer episodes contribute none. |

For example, `--start_ratio 0.0 --end_ratio 0.5 --split 2` selects the second episode from the first half of the shuffled scenes. The evaluator rounds both slice indices down. To cover all episodes, repeat with successive split indices through the maximum episode count in any scene.

### Experiment settings

The following values are the defaults in [eval_goatbench.yaml](cfg/eval_goatbench.yaml).

| Setting | Default | Role |
| --- | --- | --- |
| `seed` | 77 | Scene shuffling and NumPy sampling |
| `clear_up_memory_every_subtask` | false | Retain spatial memory between subtasks |
| `vlm_topdown_map` | true | Include the top-down map in the prompt |
| `loopnav.consistency_gate.threshold` | 0.60 | Minimum agreement for a memory update |
| `loopnav.oscillation.history_window` | 5 | Number of recent high-level decisions |
| `loopnav.oscillation.energy_threshold` | 5.0 | Threshold for activating oscillation control |
| `loopnav.oscillation.penalty_weight` | 0.35 | Strength of the candidate penalty |
| `success_distance` | 1.0 m | Distance-based success threshold |
| `save_visualization` | true | Retain visualizations for each run |

The history-window experiment in the paper reports its highest success rate at **K = 8** on 50 HM3D episodes. To try that setting, set `loopnav.oscillation.history_window` to `8`. Matching the reported experiment also requires the same evaluation episodes and model settings.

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
