#!/bin/bash

set -e

echo "Setting up CS286 project folders..."

# Model checkpoints
mkdir -p checkpoints/biomedparse
mkdir -p checkpoints/medsam

# Dataset directories
mkdir -p data/BUSI
mkdir -p data/Kvasir-SEG
mkdir -p data/CVC-ClinicDB
mkdir -p data/LIDC-IDRI

# Model source code
mkdir -p models/BiomedParse
mkdir -p models/MedSAM

# Project source code
mkdir -p src/inference
mkdir -p src/evaluation
mkdir -p src/experiments

# Experiment outputs
mkdir -p outputs/predictions
mkdir -p outputs/visualizations
mkdir -p outputs/metrics

# Utility scripts
mkdir -p scripts

echo ""
echo "Folder structure created successfully!"
echo ""
tree -L 3 -d 2>/dev/null || find . -maxdepth 3 -type d | sort

