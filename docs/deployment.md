# Deployment Guide

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Configuration](#configuration)
4. [Running Locally](#running-locally)
5. [Production Deployment](#production-deployment)
6. [Docker Deployment](#docker-deployment)
7. [Cloud Deployment](#cloud-deployment)
8. [Monitoring](#monitoring)
9. [Troubleshooting](#troubleshooting)

---

## Prerequisites

### System Requirements

- **Python:** 3.9 or higher
- **Memory:** Minimum 4GB RAM (8GB+ recommended)
- **Storage:** 10GB free space (for models)

### LLM Provider Options

Choose one or more:

#### Option 1: Ollama (Local)
```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Pull models
ollama pull llama2        # Main model
ollama pull llama2:7b     # Flash model (same or smaller)

# Verify
ollama list
```

#### Option 2: OpenAI
```bash
# Get API key from: https://platform.openai.com/api-keys
export OPENAI_API_KEY="sk-..."
```

#### Option 3: Anthropic
```bash
# Get API key from: https://console.anthropic.com/
export ANTHROPIC_API_KEY="sk-ant-..."
```

---

## Installation

### From Source

```bash
# Clone repository
git clone https://github.com/hallucination-delay/hallucination-delay.git
cd hallucination-delay

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .

# For development
pip install -e ".[dev]"
```

### Using pip (when published)

```bash
pip install hallucination-delay
```

---

## Configuration

### Default Configuration

The framework includes a default configuration at `src/config/default.yaml`. 

### Custom Configuration

Create a custom config file:

```bash
cp src/config/default.yaml my_config.yaml
```

Edit `my_config.yaml`:

```yaml
# Example: Use OpenAI for main, Ollama for flash
main:
  model: "gpt-3.5-turbo"
  provider: "openai"
  temperature: 0.7

flash:
  model: "llama2"
  provider: "ollama"
  interval_turns: 3

detector:
  interval_turns: 2
  entropy_threshold: 2.0
  enable_consistency: true

providers:
  openai:
    api_key_env: "OPENAI_API_KEY"
  ollama:
    base_url: "http://localhost:11434"
```

### Environment Variables

Create a `.env` file:

```bash
# API Keys
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...

# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434

# Logging
LOG_LEVEL=INFO
```

---

## Running Locally

### Streamlit UI

```bash
# With default config
streamlit run src/ui/streamlit_app.py

# With custom config
HALLUCINATION_DELAY_CONFIG=my_config.yaml streamlit run src/ui/streamlit_app.py
```

Access at: http://localhost:8501

### Python Script

```python
from src.config_loader import load_config, create_orchestrator_config
from src.orchestrator import HallucinationOrchestrator

# Load config
config = load_config("my_config.yaml")
orch_config = create_orchestrator_config(config)

# Create orchestrator
orchestrator = HallucinationOrchestrator(orch_config)

# Process messages
response, detection = orchestrator.process_user_message("Hello!")
print(response)
```

### Command Line Demo

```bash
# Run local Ollama example
python examples/run_local_ollama.py

# Simulate hallucination detection
python examples/simulate_hallucination.py
```

---

## Production Deployment

### Architecture

For production, deploy as a web service:

```
┌─────────┐      ┌────────────────┐      ┌──────────┐
│ Client  │─────▶│ Web Server     │─────▶│ LLM      │
│ (Web)   │      │ (FastAPI/      │      │ Provider │
└─────────┘      │  Flask)        │      └──────────┘
                 │                │
                 │ Orchestrator   │
                 │ Components     │
                 └────────────────┘
```

### FastAPI Example

Create `api_server.py`:

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.config_loader import load_config, create_orchestrator_config
from src.orchestrator import HallucinationOrchestrator

app = FastAPI()

# Initialize orchestrator
config = load_config()
orch_config = create_orchestrator_config(config)
orchestrator = HallucinationOrchestrator(orch_config)

class MessageRequest(BaseModel):
    message: str
    stream: bool = False

class MessageResponse(BaseModel):
    response: str
    hallucination_detected: bool
    detection_score: float | None = None

@app.post("/chat", response_model=MessageResponse)
async def chat(request: MessageRequest):
    try:
        response, detection = orchestrator.process_user_message(
            request.message, 
            stream=request.stream
        )
        
        return MessageResponse(
            response=response,
            hallucination_detected=detection.is_hallucinating if detection else False,
            detection_score=detection.score if detection else None
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/status")
async def status():
    return orchestrator.get_system_status()

@app.post("/reset")
async def reset():
    orchestrator.reset()
    return {"status": "reset"}
```

Run with:

```bash
pip install fastapi uvicorn
uvicorn api_server:app --host 0.0.0.0 --port 8000
```

### Process Management

Use a process manager for reliability:

#### Using systemd

Create `/etc/systemd/system/hallucination-delay.service`:

```ini
[Unit]
Description=Hallucination Delay Framework
After=network.target

[Service]
Type=simple
User=hallucination-delay
WorkingDirectory=/opt/hallucination-delay
Environment="PATH=/opt/hallucination-delay/venv/bin"
Environment="OPENAI_API_KEY=sk-..."
ExecStart=/opt/hallucination-delay/venv/bin/uvicorn api_server:app --host 0.0.0.0 --port 8000
Restart=always

[Install]
WantedBy=multi-user.target
```

Enable and start:

```bash
sudo systemctl enable hallucination-delay
sudo systemctl start hallucination-delay
sudo systemctl status hallucination-delay
```

#### Using Supervisor

Install supervisor:

```bash
pip install supervisor
```

Create config `/etc/supervisor/conf.d/hallucination-delay.conf`:

```ini
[program:hallucination-delay]
command=/opt/hallucination-delay/venv/bin/uvicorn api_server:app --host 0.0.0.0 --port 8000
directory=/opt/hallucination-delay
user=hallucination-delay
autostart=true
autorestart=true
stderr_logfile=/var/log/hallucination-delay/err.log
stdout_logfile=/var/log/hallucination-delay/out.log
environment=OPENAI_API_KEY="sk-..."
```

---

## Docker Deployment

### Dockerfile

Create `Dockerfile`:

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY pyproject.toml .
COPY src/ src/
COPY examples/ examples/

# Install Python dependencies
RUN pip install --no-cache-dir -e .

# Expose ports
EXPOSE 8501 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD curl -f http://localhost:8501/_stcore/health || exit 1

# Default command (Streamlit UI)
CMD ["streamlit", "run", "src/ui/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

### Docker Compose

Create `docker-compose.yml`:

```yaml
version: '3.8'

services:
  hallucination-delay:
    build: .
    ports:
      - "8501:8501"  # Streamlit
      - "8000:8000"  # API (if using FastAPI)
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - ANTHROPIC_API_KEY=${ANTHROPIC_API_KEY}
    volumes:
      - ./src/config:/app/src/config
      - ./logs:/app/logs
    restart: unless-stopped

  # Optional: Local Ollama service
  ollama:
    image: ollama/ollama:latest
    ports:
      - "11434:11434"
    volumes:
      - ollama_data:/root/.ollama
    restart: unless-stopped

volumes:
  ollama_data:
```

Run:

```bash
# Build and start
docker-compose up -d

# View logs
docker-compose logs -f

# Stop
docker-compose down
```

---

## Cloud Deployment

### AWS Deployment

#### Using ECS (Fargate)

1. **Build and push Docker image:**

```bash
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com
docker build -t hallucination-delay .
docker tag hallucination-delay:latest <account-id>.dkr.ecr.us-east-1.amazonaws.com/hallucination-delay:latest
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/hallucination-delay:latest
```

2. **Create ECS task definition**
3. **Deploy to ECS Fargate**
4. **Configure ALB for load balancing**

#### Using Lambda (for API)

Package as Lambda function with API Gateway.

### Google Cloud

Deploy to Cloud Run:

```bash
gcloud run deploy hallucination-delay \
  --image gcr.io/PROJECT_ID/hallucination-delay \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated
```

### Azure

Deploy to Azure Container Instances or App Service.

---

## Monitoring

### Logging

View logs:

```bash
# Streamlit logs
tail -f logs/hallucination_delay.log

# Docker logs
docker-compose logs -f hallucination-delay

# Systemd logs
journalctl -u hallucination-delay -f
```

### Metrics (Future Enhancement)

Access Prometheus metrics at `/metrics` endpoint:

```bash
curl http://localhost:8000/metrics
```

Example metrics:
- `detector_runs_total`
- `detector_alerts_total`
- `flash_resummarizations_total`
- `main_restart_total`

### Health Checks

```bash
# API health
curl http://localhost:8000/status

# Streamlit health
curl http://localhost:8501/_stcore/health
```

---

## Troubleshooting

### Common Issues

#### Ollama Connection Failed

```
Error: ollama_health_check_failed
```

**Solution:**
- Verify Ollama is running: `ollama list`
- Check base URL in config
- Ensure firewall allows port 11434

#### OpenAI API Errors

```
Error: openai_generate_failed
```

**Solution:**
- Verify API key is set: `echo $OPENAI_API_KEY`
- Check API quota and billing
- Verify model name in config

#### Out of Memory

```
MemoryError: ...
```

**Solution:**
- Reduce `context_limit_tokens` in config
- Use smaller models
- Increase system memory
- Enable notepad trimming

#### Slow Detection

**Solution:**
- Disable consistency checks (use only entropy)
- Reduce `num_consistency_samples`
- Use faster flash model
- Increase `detector_interval_turns`

### Debug Mode

Enable debug logging:

```yaml
# config.yaml
logging:
  level: "DEBUG"
  include_diagnostics: true
```

Or via environment:

```bash
export LOG_LEVEL=DEBUG
streamlit run src/ui/streamlit_app.py
```

### Getting Help

1. Check logs for detailed error messages
2. Review configuration against examples
3. Test provider connectivity separately
4. Open GitHub issue with logs and config

---

## Performance Tuning

### Optimize for Latency

```yaml
detector:
  enable_consistency: false  # Disable slow checks
  interval_turns: 5          # Check less frequently

flash:
  interval_turns: 10         # Summarize less often
  model: "llama2:7b"        # Use smaller model
```

### Optimize for Accuracy

```yaml
detector:
  enable_consistency: true
  num_consistency_samples: 5
  interval_turns: 2

flash:
  interval_turns: 3
  resummary_interval: 2
```

### Optimize for Cost (Cloud APIs)

```yaml
main:
  model: "gpt-3.5-turbo"    # Cheaper model
  provider: "openai"

flash:
  model: "llama2"           # Free local model
  provider: "ollama"

detector:
  interval_turns: 5         # Reduce API calls
```

---

## Backup and Recovery

### Export Session Data

```python
# Via UI: Click "Export Logs" button

# Programmatically:
status = orchestrator.get_system_status()
import json
with open("backup.json", "w") as f:
    json.dump(status, f, indent=2)
```

### Restore Session

Currently manual restoration. Future enhancement will support session persistence.

---

## Security Best Practices

1. **API Keys:** Always use environment variables, never commit to git
2. **Network:** Use HTTPS in production
3. **Access:** Implement authentication for API endpoints
4. **Logs:** Redact sensitive information
5. **Updates:** Keep dependencies updated

---

For more information, see [Architecture Documentation](architecture.md).

