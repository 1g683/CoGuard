# CoGuard: Securing Collaborative Perception against Adversarial GPS Attacks

CoGuard detects adversarial GPS perturbations by comparing ego-only and collaborative detections. When an attack is detected, CoGuard uses the two vehicles’ point clouds to estimate vertical and horizontal position corrections for each neighboring vehicle and reruns collaborative inference.

## Setup

Start with the [AdvGPS codebase and installation instructions](https://github.com/jinlong17/AdvGPS). Our experiments used Python 3.9, PyTorch 2.1.2, and CUDA 11.8. The defense also uses Open3D, SciPy, and PyYAML with LibYAML support.

Copy the following folders and script into `opencood/tools/` in your local AdvGPS repository. Run the example below from the AdvGPS repository root.

```text
AdvGPS/
└── opencood/tools/
    ├── defense/
    ├── cbm_advgps/
    ├── icp_baseline_advgps/
    ├── hypes_yaml/
    └── own_timing_report.py
```

## Data and downloads

We evaluate on the Culver City test split of [OPV2V](https://mobility-lab.seas.ucla.edu/opv2v/). Download the split and update the dataset paths in the selected YAML to match your installation. Keep the original test-frame ordering so that frame IDs match the supplied perturbations.

| Download | Contents |
|---|---|
| [Model weights (model.rar)](https://drive.google.com/file/d/1PaI_9sW90AKUvAEEbPtEG-KVLf5eyoCN/view?usp=drive_link) | Pretrained weights for F-Cooper, AttFuse, V2X-ViT, and CoBEVT |
| [GPS perturbations (attacked_pose.rar)](https://drive.google.com/file/d/1Li8EC6OzAVjHbTFpDv103ALqexLLzXGN/view?usp=drive_link) | Precomputed perturbations for the 550 test frames, grouped by attack method |

Pass the checkpoint file to `--model` and the selected method’s `attacked_pose/` directory to `--attacked_pose_path`. Each such directory contains `0.npy` through `549.npy`. The directory names used in our experiments are `RBA-VoxelNet`, `SOK-VoxelNet` (PAA in the paper), `IFSGM-VoxelNet` (I-FGSM), `PGD-VoxelNet`, and `AdvGPS-VoxelNet`.

## Evaluate CoGuard

For example, to evaluate F-Cooper under PGD, set the paths to your extracted files. The command below assumes the checkpoint is under `model/` and the five attack directories are under `perturbations/`.

```bash
python opencood/tools/defense/run_defense.py \
  --hypes_yaml opencood/tools/hypes_yaml/point_pillar_fcooper.yaml \
  --model model/pointpillar_fcooper/latest.pth \
  --attacked_pose_path perturbations/PGD-VoxelNet/attacked_pose \
  --attack_ratio 0.5 \
  --save_path results/fcooper_pgd
```

The output includes attack detection metrics, 3D detection AP, per-frame logs, and timing statistics.

## Acknowledgments

CoGuard builds on [AdvGPS](https://github.com/jinlong17/AdvGPS) and [OpenCOOD](https://github.com/DerrickXuNu/OpenCOOD). We thank the AdvGPS authors for releasing the code that made our evaluation possible, and the OpenCOOD and OPV2V teams for providing the collaborative perception framework and dataset.
