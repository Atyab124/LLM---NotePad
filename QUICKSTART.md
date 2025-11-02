# Hallucination Delay Framework - Quick Start Guide

Get up and running in 5 minutes!

## Prerequisites

- Python 3.9 or higher
- One of:
  - Ollama (for local models) - Recommended for getting started
  - OpenAI API key
  - Anthropic API key

## Installation

### Step 1: Install Ollama (Recommended for beginners)

```bash
# macOS/Linux
curl -fsSL https://ollama.ai/install.sh | sh

# Windows: Download from https://ollama.ai

# Pull a model
ollama pull llama2
```

### Step 2: Install the Framework

```bash
# Clone the repository
git clone https://github.com/hallucination-delay/hallucination-delay.git
cd hallucination-delay

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install
pip install -e .
```

## Quick Start Options

### Option 1: Streamlit UI (Easiest)

Launch the interactive web interface:

```bash
streamlit run src/ui/streamlit_app.py
```

Then open http://localhost:8501 in your browser.

**Features:**
- 💬 Chat interface
- 📊 Live system diagnostics
- 📜 Real-time logging
- 🔍 Detection history
- 📝 Context notepad viewer
- 💾 Export logs

### Option 2: Python Script

Create `my_chat.py`:

```python
from src.config_loader import load_config, create_orchestrator_config, setup_logging
from src.orchestrator import HallucinationOrchestrator

# Load configuration
config = load_config()
setup_logging(config.logging)

# Create orchestrator
orch_config = create_orchestrator_config(config)
orchestrator = HallucinationOrchestrator(orch_config)

# Chat loop
while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        break
    
    response, detection = orchestrator.process_user_message(user_input)
    print(f"Assistant: {response}\n")
    
    if detection and detection.is_hallucinating:
        print(f"⚠️ Hallucination detected: {detection.reason}\n")

print(f"Session stats: {orchestrator.get_system_status()}")
```

Run it:

```bash
python my_chat.py
```

### Option 3: Demo Scripts

Run example demonstrations:

```bash
# Local Ollama example
python examples/run_local_ollama.py

# Hallucination simulation
python examples/simulate_hallucination.py

# Streamlit demo (shell script)
bash examples/demo_streamlit.sh
```

## Configuration

### Using OpenAI Instead of Ollama

1. Get an API key from https://platform.openai.com/api-keys

2. Create `.env` file:
```bash
OPENAI_API_KEY=sk-your-key-here
```

3. Update `src/config/default.yaml`:
```yaml
main:
  model: "gpt-3.5-turbo"
  provider: "openai"

flash:
  model: "gpt-3.5-turbo"
  provider: "openai"
```

4. Run as normal:
```bash
streamlit run src/ui/streamlit_app.py
```

### Key Configuration Options

Edit `src/config/default.yaml`:

```yaml
# How often to check for hallucinations (lower = more frequent)
detector:
  interval_turns: 3

# How often to summarize conversation (lower = more frequent)
flash:
  interval_turns: 5

# Detection sensitivity (lower = more sensitive)
detector:
  entropy_threshold: 2.5
```

## Testing the Framework

### Run Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov-report=html
```

### Simulate a Hallucination

```bash
python examples/simulate_hallucination.py
```

This demonstrates:
- Entropy-based detection
- Notepad management
- Restart flow

## Understanding the Output

### Normal Operation

```
Turn 1: USER
What is Python?

Turn 1: ASSISTANT
Python is a high-level programming language...

✓ No hallucination detected
```

### Hallucination Detected

```
Turn 5: ASSISTANT
The the the capital capital is is Paris Paris...

⚠️ Hallucination detected: High uncertainty and repetition
🚨 Hallucination detected, initiating context refresh
✅ Context refresh complete (restart #1)
```

## Next Steps

1. **Explore the UI:** Try the Streamlit interface to see live logging
2. **Read Documentation:** See `docs/architecture.md` for system design
3. **Customize Configuration:** Tune detection thresholds for your use case
4. **Deploy:** See `docs/deployment.md` for production deployment

## Common Issues

### Ollama Connection Failed

```bash
# Check if Ollama is running
ollama list

# If not, start it
ollama serve
```

### Import Errors

```bash
# Make sure you're in the virtual environment
source venv/bin/activate

# Reinstall
pip install -e .
```

### Slow Response Times

Reduce detection frequency:

```yaml
detector:
  interval_turns: 5    # Check less often
  enable_consistency: false  # Disable slow checks
```

## Getting Help

- **Documentation:** See `docs/` directory
- **Examples:** See `examples/` directory
- **Issues:** https://github.com/hallucination-delay/hallucination-delay/issues

## What's Next?

Try these experiments:

1. **Test different models:**
   ```bash
   ollama pull mistral
   # Update config to use mistral
   ```

2. **Tune detection sensitivity:**
   - Lower `entropy_threshold` = more sensitive
   - Enable `consistency` checks for higher accuracy

3. **Monitor system stats:**
   - Check the sidebar in Streamlit UI
   - Export logs for analysis

4. **Deploy to production:**
   - Follow `docs/deployment.md`
   - Set up monitoring and alerts

## Example Session

```bash
$ streamlit run src/ui/streamlit_app.py

  You can now view your Streamlit app in your browser.
  Local URL: http://localhost:8501

# Open browser, start chatting!

User: "Tell me about quantum physics"
Assistant: [Provides explanation]
✓ Detection passed

User: "What's the capital of France?"
Assistant: "The the the Paris Paris Paris..."
⚠️ Hallucination detected!
🔄 Context refreshed automatically
```

Happy experimenting! 🚀

