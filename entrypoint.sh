#!/bin/sh

# Exit immediately if any script fails
set -e

echo "Starting Kaggle data pull..."
python ./kaggle_pull.py

echo "Starting Ollama model pull..."
python ./ollama_pull.py

echo "All initialization steps completed successfully!"

echo "Starting Data Process..."
python ./legal_eval.py
