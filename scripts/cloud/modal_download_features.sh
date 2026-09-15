#!/usr/bin/env bash
# Restore the two extracted-feature folders from the Modal volume "eeg-data-volume"
# without pulling the other (unneeded) large folders in that volume.
#
# Run this yourself in a normal terminal (Git Bash) from the project root:
#   bash scripts/cloud/modal_download_features.sh
#
# Requires: `pip install modal` and `modal setup` (or `modal token new`) already done
# in whatever environment you run this from.
set -euo pipefail

VOLUME="eeg-data-volume"

for window in 1s 4s; do
    remote="Data/ExtractedFeatures_${window}"
    local="Data/ExtractedFeatures_${window}"

    # A previous run of this script may have left a single concatenated
    # blob file here instead of a directory (modal CLI quirk: it only
    # downloads a directory's contents as separate files if the local
    # destination already exists as a directory). Clear that out.
    if [ -f "$local" ]; then
        echo "Removing bad single-file artifact from a previous attempt: $local"
        rm -f "$local"
    fi

    mkdir -p "$local"

    if [ -n "$(ls -A "$local" 2>/dev/null)" ]; then
        echo "Skipping $local — already has files."
        continue
    fi

    echo "Downloading $remote -> $local ..."
    modal volume get "$VOLUME" "$remote" "$local"
done

echo
echo "Done. Contents:"
for window in 1s 4s; do
    d="Data/ExtractedFeatures_${window}"
    if [ -d "$d" ]; then
        echo "  $d: $(find "$d" -type f | wc -l) files"
    else
        echo "  $d: MISSING"
    fi
done
