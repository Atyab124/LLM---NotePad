# Hallucination Delay Framework - Architecture

## Overview

The Hallucination Delay Framework is designed to detect and mitigate LLM hallucinations in real-time through automatic context refresh. The architecture follows a multi-agent orchestration pattern inspired by AWS Strands.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Orchestrator Layer                           │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │         HallucinationOrchestrator                        │  │
│  │  - Coordinates all components                            │  │
│  │  - Manages restart flow                                  │  │
│  │  - Tracks session state                                  │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
         │                    │                    │
         ▼                    ▼                    ▼
┌─────────────────┐  ┌─────────────────┐  ┌──────────────────┐
│  ChatHandler    │  │ FlashSummarizer │  │  Hallucination   │
│  (Main LLM)     │  │  (Flash LLM)    │  │    Detector      │
│                 │  │                 │  │                  │
│ - Conversation  │  │ - Periodic      │  │ - Entropy check  │
│ - Turn history  │  │   summarization │  │ - Consistency    │
│ - Streaming     │  │ - Stateless     │  │ - Metamorphic    │
└─────────────────┘  └─────────────────┘  └──────────────────┘
         │                    │                    │
         └────────────────────┴────────────────────┘
                              │
                              ▼
                    ┌──────────────────┐
                    │ Context Notepad  │
                    │                  │
                    │ - Append-only    │
                    │ - Auto-trimming  │
                    │ - LIFO eviction  │
                    └──────────────────┘
```

## Core Components

### 1. Orchestrator

**File:** `src/orchestrator.py`

**Responsibilities:**
- Coordinates the three main agents (Chat, Flash, Detector)
- Manages the hallucination restart flow
- Tracks session metrics and state
- Provides unified status interface

**Key Methods:**
- `process_user_message()`: Main entry point for user interactions
- `_handle_hallucination_detected()`: Restart flow coordinator
- `get_system_status()`: Comprehensive status reporting
- `reset()`: Session reset

### 2. ChatHandler (Main LLM)

**File:** `src/components/chat_handler.py`

**Responsibilities:**
- Manages primary conversation with users
- Maintains turn history
- Handles streaming responses
- Supports context injection on restart

**Key Features:**
- Provider-agnostic through adapter pattern
- Full conversation history tracking
- Metadata support for diagnostics
- Clean restart with compact context

### 3. FlashSummarizer (Flash LLM)

**File:** `src/components/flash_summarizer.py`

**Responsibilities:**
- Periodically summarizes conversation turns
- Maintains context notepad
- Performs resummarization when needed
- Stateless operation (no persistent CoT)

**Key Features:**
- Configurable summarization intervals
- Automatic resummarization at intervals
- Token-aware summarization
- Fallback handling

**Summarization Flow:**
```
1. Every N turns → summarize recent turns
2. Append summary to notepad
3. Every M intervals → resummarize entire notepad
4. Replace notepad with compact version
5. On hallucination → force resummarization for restart
```

### 4. HallucinationDetector

**File:** `src/components/hallucination_detector.py`

**Responsibilities:**
- Monitors LLM outputs for hallucination signals
- Combines multiple detection methods
- Provides confidence scores and diagnostics

**Detection Methods:**

#### a. Entropy-Based Detection
- **Primary method** when logprobs available
- Calculates token-level uncertainty
- High entropy → potential hallucination
- Fallback: word diversity analysis

#### b. Self-Consistency / Metamorphic Checks
- Generates prompt mutations
- Samples multiple responses
- Measures consistency across samples
- Low consistency → potential hallucination

#### c. Internal Representation Probes (Optional)
- Advanced MHAD-style detection
- Requires model internals access
- Linear probing for hallucination signatures
- Disabled by default (MVP)

**Aggregation:**
```python
score = Σ(signal_i × weight_i) / Σ(weight_i)
is_hallucinating = score > 0.5
confidence = |score - 0.5| × 2
```

### 5. Context Notepad

**File:** `src/components/notepad.py`

**Responsibilities:**
- Stores flash-generated summaries
- Enforces token limits
- Prioritizes recent entries (LIFO)
- Provides compact context export

**Eviction Policy:**
```
When total_tokens > context_limit:
  1. Remove oldest entry
  2. Repeat until under limit
  3. Always keep at least 1 entry
```

### 6. LLM Adapters

**Files:** `src/adapters/llm_adapter.py`, `src/adapters/flash_adapter.py`

**Responsibilities:**
- Unified interface across providers
- Provider-specific implementations
- Health checks and error handling

**Supported Providers:**
- Ollama (local models)
- OpenAI (GPT models)
- Anthropic (Claude models)
- Extensible for Bedrock, Azure, etc.

## Data Flow

### Normal Conversation Flow

```
1. User sends message
   ↓
2. Orchestrator → ChatHandler.generate()
   ↓
3. ChatHandler → LLM Adapter → Provider API
   ↓
4. Response returned to user
   ↓
5. [If at flash interval] FlashSummarizer.process_turns()
   ↓
6. Flash LLM summarizes → Notepad.append()
   ↓
7. [If at detector interval] Detector.check()
   ↓
8. Detector analyzes recent outputs
   ↓
9. If hallucination → trigger restart flow
```

### Hallucination Restart Flow

```
1. Detector.check() returns is_hallucinating=True
   ↓
2. Orchestrator logs: "Hallucination detected, initiating context refresh"
   ↓
3. FlashSummarizer.force_resummarize()
   ↓
4. Flash LLM generates compact_context from notepad
   ↓
5. ChatHandler.restart_with_context(compact_context)
   ↓
6. Chat history cleared, new instance initialized
   ↓
7. Compact context prepended to system prompt
   ↓
8. Conversation continues from last safe state
   ↓
9. Orchestrator logs: "Context refresh complete"
```

## Configuration System

**File:** `src/config_loader.py`

**Features:**
- YAML-based configuration
- Pydantic validation
- Environment variable support
- Sensible defaults

**Configuration Hierarchy:**
```yaml
flash:
  interval_turns: 5
  model: "llama2"
  context_limit_tokens: 2048

detector:
  interval_turns: 3
  entropy_threshold: 2.5
  enable_entropy: true
  enable_consistency: true

main:
  model: "llama2"
  provider: "ollama"
  restarts_allowed: 10

providers:
  ollama:
    base_url: "http://localhost:11434"
  openai:
    api_key_env: "OPENAI_API_KEY"
```

## Logging & Observability

**Structured Logging:**
- JSON format for machine parsing
- Contextual information binding
- Configurable log levels
- Event-based logging

**Key Events:**
- `model_call`: LLM generation events
- `flash_summary_created`: Summarization events
- `detector_result`: Detection results
- `restart_event`: Context refresh events
- `hallucination_detected`: Alert events

**Metrics (Future):**
- Prometheus-compatible exposition
- `detector_runs_total`
- `detector_alerts_total`
- `flash_resummarizations_total`
- `main_restart_total`

## UI Architecture

**File:** `src/ui/streamlit_app.py`

**Components:**
- Chat interface (main column)
- Live logs (side panel)
- System diagnostics (expandable)
- Session statistics (sidebar)
- Export capabilities

**State Management:**
- Streamlit session state
- Orchestrator instance persistence
- Message history
- Detection history

## Extension Points

### Adding New Providers

1. Implement `LLMProviderAdapter` interface
2. Add to `create_adapter()` factory
3. Update configuration schema
4. Add provider-specific settings

### Adding Detection Methods

1. Implement detection method in `HallucinationDetector`
2. Add signal to aggregation pipeline
3. Configure weights in config
4. Enable/disable via config flag

### Custom Summarization Strategies

1. Extend `FlashSummarizer`
2. Override `process_turns()` or `_run_resummarization()`
3. Implement custom prompt templates
4. Configure intervals and thresholds

## Performance Considerations

**Flash Summarization:**
- Use small, fast models (e.g., 7B parameter models)
- Target < 3s latency per summarization
- Batch operations when possible

**Hallucination Detection:**
- Balance detection frequency vs. latency
- Entropy check is faster than consistency
- Consistency requires N additional LLM calls
- Target < 5s detection latency

**Context Management:**
- Notepad token limit prevents unbounded growth
- LIFO eviction maintains recent context
- Resummarization compresses periodically

## Security & Privacy

**Best Practices:**
- Redact PII in logs (configure redaction)
- API keys via environment variables
- No sensitive data in notepad summaries
- Rate limiting on provider adapters

**Recommendations:**
- Use local models for sensitive data
- Implement audit logging
- Review compact context before restart
- Manual override for high-stakes applications

## Testing Strategy

**Unit Tests:**
- Component isolation
- Mock LLM responses
- Edge case coverage

**Integration Tests:**
- Multi-component coordination
- Configuration loading
- Restart flow validation

**Manual Testing:**
- Streamlit UI testing
- Real LLM integration
- Hallucination scenarios

## Future Enhancements

**Planned Features:**
- RAG-based fact verification
- Multi-modal hallucination detection
- Distributed deployment support
- Real-time metrics dashboard
- A/B testing framework
- Fine-tuned detection models

**Research Integration:**
- MHAD internal probes
- Advanced entropy estimators
- Uncertainty quantification
- Causal reasoning checks

