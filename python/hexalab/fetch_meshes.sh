#!/bin/sh
# Download only the HexaLab meshes used here (the datasets are copyrighted by
# the respective paper authors and are not redistributed with the paper).
set -e
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/cnr-isti-vclab/HexaLab hexalab
cd hexalab
git sparse-checkout init --no-cone
cat > .git/info/sparse-checkout <<'PAT'
/datasets/*/*anc101*
/datasets/*/anc101/*
/datasets/*/*impeller*
/datasets/*/impeller/impeller.mesh
PAT
git checkout HEAD
