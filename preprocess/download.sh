#!/bin/bash
# Downloads version 2 of the PaSTS dataset and writes the model inputs to data/PaSTS/
set -euo pipefail
cd "$(dirname "$0")"

URL=https://zenodo.org/records/25322190/files
wget -c "$URL/PaSTS.zip"
wget -c "$URL/reannotations.csv"
md5sum -c <<EOF
bd050ae20e351891f5c62e43ca9da24f  PaSTS.zip
a8648ac4031d864a5559e15c6a8b2d17  reannotations.csv
EOF

unzip -n PaSTS.zip "PaSTS/preprocessed/*"
uv run python preprocess.py
