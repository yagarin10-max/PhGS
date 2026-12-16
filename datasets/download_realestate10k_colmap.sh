#!/usr/bin/env bash
# Download Flash3D's RealEstate10K metadata and COLMAP point clouds
# (from https://github.com/eldar/flash3d) into data/RealEstate10K and verify the checksums.
# Run from the repository root.
set -euo pipefail

DATA_PATH=${1:-data/RealEstate10K}
ROOT_URL=https://thor.robots.ox.ac.uk/flash3d
file_list=(
    test.pickle.gz
    train.pickle.gz
    pcl.test.tar
    pcl.train.tar
    valid_seq_ids.train.pickle.gz
    SHA512SUMS
)

mkdir -p "$DATA_PATH"
cd "$DATA_PATH"
for item in "${file_list[@]}"; do
    curl -fL -O "$ROOT_URL/$item"
done
sha512sum -c SHA512SUMS
