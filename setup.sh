#!/bin/bash
# Setup script for Gender Bias Analysis System

set -e

echo "======================================"
echo "Gender Bias Analysis System - Setup"
echo "======================================"
echo ""

# Check Python version
echo "[1/4] Checking Python version..."
python3 --version

# Create virtual environment
echo ""
echo "[2/4] Creating virtual environment..."
if [ ! -d "venv" ]; then
    python3 -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

# Activate virtual environment
echo ""
echo "[3/4] Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo ""
echo "[4/4] Installing dependencies..."
echo "This may take a few minutes..."
pip install --upgrade pip
pip install -r requirements.txt

echo ""
echo "======================================"
echo "✓ Setup complete!"
echo "======================================"
echo ""
echo "To get started:"
echo "  1. Activate the environment: source venv/bin/activate"
echo "  2. Run Jupyter: jupyter notebook"
echo "  3. Open: notebooks/01_data_exploration.ipynb"
echo ""
echo "Or test the configuration:"
echo "  python src/config.py"
echo ""
