#!/bin/bash

echo "==============================================="
echo "Video Watermarking System Demo"
echo "Advanced DWT-DCT-SVD with Motion-Based Robustness"
echo "==============================================="

echo ""
echo "Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "Starting demonstration..."
python demo.py

echo ""
echo "Demo completed! Check the demo_results folder for outputs."
