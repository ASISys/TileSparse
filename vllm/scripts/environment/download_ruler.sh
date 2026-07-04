#!/usr/bin/env bash

source .venv/bin/activate
which python

python -m nltk.downloader punkt_tab
python evaluations/ruler/dsv3.py gen_dataset
