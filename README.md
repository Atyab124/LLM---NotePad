# Hallucination Delay Framework

> **An open-source Python framework for detecting and mitigating LLM hallucinations with automatic context refresh**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

## 🎯 Overview

The Hallucination Delay Framework runs a primary chat-capable LLM that interacts with users while monitoring for hallucinations in real-time. When hallucinations are detected, the system automatically refreshes the context and restarts the conversation from a clean state.

**Key Features:**
- 🔍 **Real-time hallucination detection** using entropy analysis and metamorphic validation
- ⚡ **Lightweight flash summarizer** that maintains compact context notepad
- 🔄 **Automatic context refresh** on hallucination detection
- 🎨 **Beautiful Streamlit UI** with live logging and chat interface
- 🔌 **Provider-agnostic** - works with Ollama, OpenAI, Anthropic, Bedrock, and local models
- 🧩 **Modular architecture** using Strands agent orchestration

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/hallucination-delay/hallucination-delay.git
cd hallucination-delay

# Install dependencies
pip install -e .

# For development
pip install -e ".[dev]"
```

### Running with Ollama (Local)

```bash
# Start Ollama and pull a model
ollama pull llama2

# Run the Streamlit UI
streamlit run src/ui/streamlit_app.py
```

### Running with OpenAI

```bash
# Set your API key
export OPENAI_API_KEY="your-key-here"

# Run the Streamlit UI
streamlit run src/ui/streamlit_app.py
```

## 🏗️ Architecture

The framework consists of three parallel components orchestrated by Strands:

1. **ChatHandler (Main LLM)** - Manages the primary conversation with users
2. **FlashSummarizer (Flash LLM)** - Maintains a compact, factual context notepad
3. **HallucinationDetector** - Monitors outputs for hallucination signals

```
┌─────────────────────────────────────────────────────────────┐
│                     Orchestrator (Strands)                   │
└───────┬──────────────────┬──────────────────┬───────────────┘
        │                  │                  │
        ▼                  ▼                  ▼
┌──────────────┐  ┌─────────────────┐  ┌──────────────────┐
│ ChatHandler  │  │ FlashSummarizer │  │ Hallucination    │
│ (Main LLM)   │  │ (Flash LLM)     │  │ Detector         │
└──────────────┘  └─────────────────┘  └──────────────────┘
        │                  │                  │
        └──────────────────┴──────────────────┘
                           │
                           ▼
                  ┌────────────────┐
                  │ Context Notepad │
                  └────────────────┘
```

### Hallucination Detection & Restart Flow

When a hallucination is detected:

1. **Detection**: Hallucination detector flags suspicious output
2. **Logging**: System logs `Hallucination detected, initiating context refresh`
3. **Summarization**: Flash LLM resummarizes the context notepad
4. **Restart**: Main LLM reinitializes with fresh, compact context
5. **Resume**: Conversation continues from last safe state

## 📊 Detection Methods

The framework uses multiple robust techniques:

- **Entropy Analysis**: Token-level uncertainty detection ([Nature 2024](https://www.nature.com/articles/s41586-024-07421-0))
- **Metamorphic Checks**: Prompt mutation and self-consistency validation
- **Internal Probes**: Optional linear-probe hallucination detection (MHAD)
- **Configurable Thresholds**: Fine-tune sensitivity for your use case

## 📁 Project Structure

```
hallucination-delay/
├── src/
│   ├── __init__.py
│   ├── orchestrator.py           # Strands agent orchestration
│   ├── adapters/
│   │   ├── llm_adapter.py        # Base adapter interface
│   │   └── flash_adapter.py      # Flash summarizer adapter
│   ├── components/
│   │   ├── chat_handler.py       # Main LLM conversation handler
│   │   ├── flash_summarizer.py   # Lightweight summarizer
│   │   ├── hallucination_detector.py  # Detection engine
│   │   └── notepad.py            # Context notepad manager
│   ├── ui/
│   │   └── streamlit_app.py      # Streamlit interface
│   └── config/
│       └── default.yaml          # Default configuration
├── tests/
│   ├── test_detector.py
│   └── test_flash.py
├── examples/
│   ├── run_local_ollama.py
│   └── demo_streamlit.sh
├── docs/
│   ├── architecture.md
│   └── deployment.md
└── pyproject.toml
```

## ⚙️ Configuration

Edit `src/config/default.yaml` to customize:

```yaml
flash:
  interval_turns: 5              # Summarize every N turns
  resummary_interval: 3          # Resummarize every 3 intervals
  model: "llama2"                # Flash model name
  context_limit_tokens: 2048     # Flash model context limit

detector:
  interval_turns: 3              # Check every N turns
  entropy_threshold: 2.5         # Entropy detection threshold
  weights:
    entropy: 0.6
    consistency: 0.4

main:
  model: "llama2"                # Main LLM model
  provider: "ollama"             # ollama | openai | anthropic
  restarts_allowed: 10           # Max restarts per session

logging:
  level: "INFO"                  # DEBUG | INFO | WARNING
  destination: "stdout"          # stdout | file
```

## 🧪 Testing

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html

# Run specific test
pytest tests/test_detector.py -v
```

## 📚 Documentation

- [Architecture Overview](docs/architecture.md)
- [Deployment Guide](docs/deployment.md)
- [API Reference](docs/api.md)

## 🔗 Key References

- [Strands Agents](https://github.com/awslabs/multi-agent-orchestrator) - Multi-agent orchestration
- [Entropy-based Detection](https://www.nature.com/articles/s41586-024-07421-0) - Nature 2024
- [MHAD Approach](https://www.ijcai.org/proceedings/2024/) - IJCAI 2024
- [Streamlit LLM Examples](https://github.com/streamlit/llm-examples)

## 🤝 Contributing

Contributions are welcome! Please read our contributing guidelines and submit pull requests.

## 📄 License

MIT License - see [LICENSE](LICENSE) file for details.

## ⚠️ Disclaimer

This framework provides heuristic hallucination detection and cannot eliminate all hallucinations. For high-stakes applications, always implement additional verification layers and human oversight.

## 🙏 Acknowledgments

Built on research from:
- Nature 2024 (entropy-based detection)
- IJCAI 2024 (MHAD internal probes)
- ACM MetaQA (metamorphic validation)
- AWS Strands (multi-agent orchestration)

