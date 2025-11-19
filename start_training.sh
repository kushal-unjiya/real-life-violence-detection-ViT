#!/bin/bash
echo "🚀 Starting Comprehensive Violence Detection Training"
echo "=================================================="

# Activate virtual environment
source .venv/bin/activate

# Clean old files
echo "🧹 Cleaning old training artifacts..."
rm -rf checkpoints/*/
rm -rf logs/fit/*/
rm -rf logs/comprehensive_training/

echo "✅ Cleanup complete!"

# Change to src directory and start training
cd src
echo "🎯 Starting training with comprehensive logging..."
python train.py
