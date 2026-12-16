"""Download the official backbone checkpoints into checkpoints/.

    python -m misc.download_pretrained_models            # Flash3D and Niagara
    python -m misc.download_pretrained_models flash3d    # only one of them

The SHARP backbone is downloaded automatically by ml-sharp on first use.
"""
import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download

BACKBONES = {
    "flash3d": ("einsafutdinov/flash3d", "model_re10k_v2.pth"),
    "niagara": ("Xianzu/Niagara", "model_re10k_v54.pth"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("backbones", nargs="*", help=f"subset of {list(BACKBONES)} (default: all)")
    parser.add_argument("-o", "--out_dir", type=str, default="checkpoints")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.backbones or list(BACKBONES):
        if name not in BACKBONES:
            parser.error(f"unknown backbone {name!r}; choose from {list(BACKBONES)}")
        repo_id, filename = BACKBONES[name]
        path = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(out_dir))
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
