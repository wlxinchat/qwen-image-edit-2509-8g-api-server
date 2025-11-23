#!/bin/bash

# Qwen Image Edit API Server Startup Script
# For 8GB GPU deployment

echo "=========================================="
echo "Qwen Image Edit API Server"
echo "8GB GPU Optimized Deployment"
echo "=========================================="

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Virtual environment not found. Creating..."
    python -m venv venv
    echo "Virtual environment created."
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install/Update dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Check CUDA availability
echo "Checking CUDA availability..."
python -c "import torch; print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'CUDA Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}'); print(f'CUDA Version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"

# Create models directory if it doesn't exist
if [ ! -d "models" ]; then
    echo "Creating models directory..."
    mkdir -p models
fi

# Start the API server
echo "=========================================="
echo "Starting API server..."
echo "API will be available at: http://localhost:8000"
echo "API Docs: http://localhost:8000/docs"
echo "=========================================="

# Run with uvicorn
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
