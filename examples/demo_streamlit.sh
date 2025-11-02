#!/bin/bash
# Demo script to launch Streamlit UI for Hallucination Delay Framework

set -e

echo "====================================================================="
echo "Hallucination Delay Framework - Streamlit Demo"
echo "====================================================================="
echo ""

# Check if Ollama is running (optional)
if command -v ollama &> /dev/null; then
    echo "✓ Ollama found"
    
    # Check if Ollama server is running
    if curl -s http://localhost:11434/api/tags &> /dev/null; then
        echo "✓ Ollama server is running"
    else
        echo "⚠ Ollama server not running. Starting Ollama..."
        echo "  You may need to start Ollama manually: ollama serve"
    fi
else
    echo "⚠ Ollama not found. Install from: https://ollama.ai"
    echo "  Or set up OpenAI API key to use OpenAI instead"
fi

echo ""
echo "---------------------------------------------------------------------"
echo "Launching Streamlit UI..."
echo "---------------------------------------------------------------------"
echo ""

# Launch Streamlit
streamlit run src/ui/streamlit_app.py

echo ""
echo "Demo ended."

