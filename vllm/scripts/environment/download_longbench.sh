#!/usr/bin/env bash

DATASET_DIR="$HOME/dataset/"

mkdir -p $DATASET_DIR
cd $DATASET_DIR

# Download the "LongBench" dataset
wget "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip?download=true" -O longbench.zip
unzip longbench.zip
mv data longbench
