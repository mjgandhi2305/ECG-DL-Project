#!/usr/bin/env bash
# Clone ecg-image-kit at the pinned commit and apply our patch
# (several rhythm strips, separate calibration-pulse boxes, standard 6x2/12x1 lead order,
# no crash without a rhythm strip). Usage: scripts/setup_ecg_image_kit.sh [target_dir]
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="${1:-$REPO_ROOT/third_party/ecg-image-kit}"
COMMIT=27b90f56896c9fc78b05a83ca14844ea2637aa0b
if [ ! -d "$TARGET/.git" ]; then
  git clone -q https://github.com/alphanumericslab/ecg-image-kit.git "$TARGET"
fi
cd "$TARGET"
git checkout -q "$COMMIT"
if git apply --check "$REPO_ROOT/third_party_patches/ecg-image-kit.patch" 2>/dev/null; then
  git apply "$REPO_ROOT/third_party_patches/ecg-image-kit.patch"
  echo "patched ecg-image-kit at $TARGET"
else
  echo "patch already applied (or does not apply cleanly) at $TARGET"
fi
