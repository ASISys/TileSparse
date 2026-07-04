#!/usr/bin/env bash

which python
dataset="longbench"
setting="supplementary_quest"
mkdir -p evaluations/$dataset/.local/$setting
python evaluations/$dataset/$setting.py 2>&1 | tee evaluations/$dataset/.local/$setting/$setting.log
