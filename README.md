# PhGS: Post-Hoc Pruning and Refinement of Single-View Feed-Forward 3D Gaussian Reconstructions

**3DV 2027** · [Paper](https://arxiv.org/abs/2609.20623) · [Project page](https://yagarin10-max.github.io/PhGS/)

PhGS compacts the output of a *frozen*, pretrained single-view feed-forward 3DGS model.
It keeps a chosen fraction (the *keep ratio*) of the predicted Gaussians, sampled
according to an importance score (the importance mask, IM). A lightweight recurrent
refinement module (RRM) then updates the remaining Gaussians for `T` iterations.
The backbone is never fine-tuned; only the RRM (about 1 MB) is trained.

This repository supports three backbones:
[Flash3D](https://github.com/eldar/flash3d),
[Niagara](https://github.com/xianzuwu/Niagara) and
[SHARP](https://github.com/apple/ml-sharp).
The code builds on Flash3D's code base.

## Setup

Tested with Python 3.10, PyTorch 2.2.2 and CUDA 11.8 on an NVIDIA A100 GPU.
To build the CUDA extensions, `nvcc` (CUDA 11.8) must be on your `PATH`.

```sh
git clone https://github.com/yagarin10-max/PhGS.git
cd PhGS   # run all commands from the repository root

conda create -y -n phgs python=3.10
conda activate phgs
pip install -r requirements-torch.txt --extra-index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt

# Gaussian rasterizer used by Flash3D / Niagara
pip install --no-build-isolation \
    git+https://github.com/eldar/diff-gaussian-rasterization-w-pose@f6ac989b52b619f8522c9853d655e78813377f86

# UniDepth (depth backbone of Flash3D / Niagara), loaded from this local clone
git clone https://github.com/lpiccinelli-eth/UniDepth.git third_party/UniDepth
git -C third_party/UniDepth checkout 8d8cfe4c7ee15297099983607febf0d4f32eb3d6

# SHARP (only needed for the SHARP backbone); its dependencies are already in requirements.txt
git clone https://github.com/apple/ml-sharp.git third_party/ml-sharp
git -C third_party/ml-sharp checkout 1eaa046834b81852261262b41b0919f5c1efdd2e
pip install --no-deps -e third_party/ml-sharp
```

The first Niagara run downloads StableNormal through `torch.hub`, pinned to a fixed commit.
The first SHARP run downloads the SHARP weights and compiles the gsplat kernels.

## Data

We use RealEstate10K in the same way as Flash3D. Two pieces are needed:

```
data/
├── re10k/            # pixelSplat's chunked RealEstate10K: {train,test}/*.torch and index.json
└── RealEstate10K/    # Flash3D's metadata and COLMAP point clouds:
                      #   {train,test}.pickle.gz, pcl.{train,test}.tar, valid_seq_ids.train.pickle.gz
```

1. **Images and cameras.** Download the preprocessed RealEstate10K chunks linked in
   [pixelSplat's README](https://github.com/dcharatan/pixelsplat#acquiring-datasets).
   Put (or symlink) them at `data/re10k`.
2. **Metadata and sparse point clouds.** These come from Flash3D. The point clouds are
   used to estimate the depth scale. Run:
   ```sh
   bash datasets/download_realestate10k_colmap.sh   # downloads to data/RealEstate10K and checks SHA512 sums
   ```

If your data is stored elsewhere, symlink it into place or set `dataset.pixelsplat_data_path=...`
and `dataset.data_path=...` on the command line. Relative paths are resolved against the
repository root.

We use Flash3D's splits, unchanged:
- `splits/re10k_mine_filtered/test_files.txt` (3205 entries) is used for evaluation.
- `val_files.txt` is used for validation during training.

Training excludes the source frames of both splits.

## Checkpoints

**Backbones.** We use the official pretrained weights:
```sh
python -m misc.download_pretrained_models   # checkpoints/model_re10k_v2.pth (Flash3D), checkpoints/model_re10k_v54.pth (Niagara)
```
SHARP's weights are downloaded automatically by ml-sharp.

**PhGS (RRM) checkpoints.** These are included in this repository, in `checkpoints/` (about 1 MB each).
They contain only the RRM weights; the backbone is loaded separately.
The SHARP checkpoint is for research purposes only (see [License](#license)).

| Backbone | Keep ratio | File |
|---|---|---|
| Flash3D | 0.25 / 0.5 / 0.75 | `phgs_flash3d_keep{0.25,0.5,0.75}.pth` |
| Niagara | 0.5 | `phgs_niagara_keep0.5.pth` |
| SHARP   | 0.5 | `phgs_sharp_keep0.5.pth` |

## Evaluation

Each run writes its metrics (PSNR / SSIM / LPIPS) to the directory given by `hydra.run.dir`.
Every source view is scored at four views: the source view, the targets 5 and 10 frames
away, and a random target.

**Flash3D / Niagara** (`evaluate.py`; replace `flash3d` by `niagara` for Niagara):
```sh
# original backbone
python evaluate.py +experiment=flash3d_re10k prune.enabled=false rrm.enabled=false \
    hydra.run.dir=exp/eval/flash3d_original

# PhGS: keep 50% (IM), T = 4 refinement iterations
python evaluate.py +experiment=flash3d_re10k prune.keep_ratio=0.5 \
    train.load_weights_folder=checkpoints/phgs_flash3d_keep0.5.pth \
    hydra.run.dir=exp/eval/flash3d_keep0.5
```
The metrics are written to `metrics_re10k-full_test.json`.
Useful options:
- `rrm.iterations=T` sets the number of refinement iterations.
- `rrm.enabled=false` gives pruning only (`T = 0`).
- `prune.mask=rm` selects the random mask (RM) baseline.
- `prune.keep_ratio=r` sets the keep ratio.

**SHARP** (`evaluate_sharp.py`):
```sh
# original SHARP
python evaluate_sharp.py +experiment=sharp_re10k prune.enabled=false rrm.enabled=false \
    hydra.run.dir=exp/eval/sharp_original

# PhGS: keep 50% (IM); reports T = 0..4
python evaluate_sharp.py +experiment=sharp_re10k prune.keep_ratio=0.5 \
    eval.checkpoint=checkpoints/phgs_sharp_keep0.5.pth \
    hydra.run.dir=exp/eval/sharp_keep0.5
```
The metrics for each `T` are written to `results.json`.
To match the Flash3D protocol, SHARP's renderings are resized to 256×384 and a 5% border is cropped before scoring.

**Mask selection.** In the paper, the Gaussians to keep are sampled from the importance
distribution (`prune.selection=sample`, the default; the random seed is derived from the
frame id, so the masks are deterministic). `prune.selection=topk` is also provided, but
it is not used in the paper.

**Timing.** `evaluate.py` also reports `inference_time_sec`. This is a rough per-batch
wall-clock time that includes the first (warm-up) iterations. It is not the protocol used
for the timings in the paper.

## Training

Only the RRM is trained; the backbone stays frozen. The defaults in
`configs/experiment/*_re10k.yaml` are the paper settings: 30k steps, learning rate 1e-4,
LPIPS weight 0.5, step-wise discount γ = 0.9, target-view loss weight 0.5.

```sh
# Flash3D (or niagara_re10k for Niagara); batch size 2
python train.py +experiment=flash3d_re10k prune.keep_ratio=0.5 \
    hydra.run.dir=exp/train/flash3d_keep0.5

# Training checkpoints also contain the frozen backbone; strip them to the RRM weights:
python tools/convert_rrm_ckpt.py exp/train/flash3d_keep0.5/checkpoints \
    checkpoints/my_flash3d_keep0.5.pth --pretrain checkpoints/model_re10k_v2.pth

# SHARP; batch size 1. checkpoints/last.pth holds only the RRM weights
python train_sharp.py +experiment=sharp_re10k prune.keep_ratio=0.5 \
    hydra.run.dir=exp/train/sharp_keep0.5
```

To resume an interrupted run, repeat the `train.py` command with the same `hydra.run.dir`; it continues
from the latest checkpoint there. For `train_sharp.py`, add `++run.resume_from=<checkpoint>`.

**krMix** (Sec. 4.4, Table 4): to train a single RRM for several keep ratios, add
`"prune.train_keep_ratios=[0.25,0.5,0.75]"`. The keep ratio is then drawn uniformly
from this list at every training step. This is implemented in `train.py` (Flash3D / Niagara).

The photometric term of the loss is L1 for Flash3D and Niagara, and MSE (L2) for SHARP
(`loss.mse.type`); see the supplementary material. The logs are written for TensorBoard.

## License

The code of this repository is released under the MIT License (see `LICENSE`). This
includes the parts derived from Flash3D and Niagara, which are also MIT licensed.
Some components come with more restrictive licenses. **Check them before use:**

- `models/decoder/gauss_util.py` and the Gaussian rasterizer come from
  [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Inria).
  They may be used for non-commercial research and evaluation only.
- `models/encoder/resnet_encoder.py` comes from
  [Monodepth2](https://github.com/nianticlabs/monodepth2) (Niantic). It may be used for
  non-commercial purposes only.
- [UniDepth](https://github.com/lpiccinelli-eth/UniDepth) is licensed under CC BY-NC 4.0.
- [StableNormal](https://github.com/Stable-X/StableNormal) (used by Niagara) is licensed under Apache-2.0.
- [SHARP](https://github.com/apple/ml-sharp): the code is under Apple's sample-code license.
  The model weights are under Apple's research-only model license.
  The PhGS RRM checkpoint for SHARP (`phgs_sharp_keep0.5.pth`) is a *Model Derivative*
  of the SHARP model: it is a refinement module trained on the outputs of the
  frozen, unmodified SHARP predictor, and it does not contain SHARP's weights.
  It is distributed under the same agreement (research purposes only; a copy is in
  `licenses/LICENSE_SHARP_MODEL`).
  *Apple Machine Learning Research Model is licensed under the Apple Machine Learning
  Research Model License Agreement.*
- RealEstate10K and the pixelSplat / Flash3D preprocessed data are subject to their own terms.

## Citation

```bibtex
@inproceedings{yagawa2026phgs,
  title     = {PhGS: Post-Hoc Pruning and Refinement of Single-View Feed-Forward 3D Gaussian Reconstructions},
  author    = {Yagawa, Rinto and Cheng, Han and Schmalstieg, Dieter and Saito, Hideo and Mori, Shohei},
  booktitle = {Proc. International Conference on 3D Vision (3DV)},
  month     = apr,
  year      = {2027}
}
```

## Acknowledgements

This code builds on [Flash3D](https://github.com/eldar/flash3d),
[Niagara](https://github.com/xianzuwu/Niagara), [SHARP](https://github.com/apple/ml-sharp)
and [pixelSplat](https://github.com/dcharatan/pixelsplat). We thank the authors for
releasing their code and models.
