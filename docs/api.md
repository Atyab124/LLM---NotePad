# API Reference

Complete API documentation for the Hallucination Delay Framework.

## Core Components

### HallucinationOrchestrator

Main orchestrator coordinating all components.

```python
from src.orchestrator import HallucinationOrchestrator, OrchestratorConfig
```

#### Class: `HallucinationOrchestrator`

**Constructor:**
```python
HallucinationOrchestrator(config: OrchestratorConfig)
```

**Methods:**

##### `process_user_message()`
```python
def process_user_message(
    self, 
    user_message: str, 
    stream: bool = False
) -> tuple[str, Optional[DetectionResult]]
```

Process a user message through the full pipeline.

**Parameters:**
- `user_message` (str): User's input message
- `stream` (bool): Whether to stream the response

**Returns:**
- Tuple of (response, detection_result)

**Example:**
```python
response, detection = orchestrator.process_user_message("Hello!")
if detection and detection.is_hallucinating:
    print("Hallucination detected!")
```

##### `get_system_status()`
```python
def get_system_status(self) -> Dict[str, Any]
```

Get comprehensive system status.

**Returns:**
- Dictionary with session, chat, flash, detector, and notepad statistics

**Example:**
```python
status = orchestrator.get_system_status()
print(f"Total turns: {status['session']['total_turns']}")
print(f"Restarts: {status['session']['restart_count']}")
```

##### `reset()`
```python
def reset(self) -> None
```

Reset the orchestrator to initial state.

---

### ChatHandler

Main conversation handler.

```python
from src.components.chat_handler import ChatHandler
```

#### Class: `ChatHandler`

**Constructor:**
```python
ChatHandler(
    config: ModelConfig,
    system_prompt: str = "You are a helpful assistant.",
    initial_context: Optional[str] = None
)
```

**Methods:**

##### `generate()`
```python
def generate(
    self,
    user_message: str,
    stream: bool = False,
    **kwargs
) -> str | Iterator[str]
```

Generate response to user message.

**Example:**
```python
# Non-streaming
response = chat_handler.generate("What is Python?")

# Streaming
for chunk in chat_handler.generate("Explain AI", stream=True):
    print(chunk, end="")
```

##### `restart_with_context()`
```python
def restart_with_context(self, compact_context: str) -> None
```

Restart conversation with new compact context.

---

### HallucinationDetector

Detects hallucinations in LLM outputs.

```python
from src.components.hallucination_detector import HallucinationDetector, DetectionResult
```

#### Class: `HallucinationDetector`

**Constructor:**
```python
HallucinationDetector(
    config: ModelConfig,
    interval_turns: int = 3,
    entropy_threshold: float = 2.5,
    consistency_threshold: float = 0.7,
    enable_entropy: bool = True,
    enable_consistency: bool = True,
    enable_internal_probes: bool = False,
    num_consistency_samples: int = 3,
    weights: Dict[str, float] = None
)
```

**Methods:**

##### `check()`
```python
def check(
    self,
    recent_turns: List[ConversationTurn],
    current_turn: int
) -> DetectionResult
```

Check recent turns for hallucination signals.

**Returns:**
- `DetectionResult` with hallucination verdict and diagnostics

**Example:**
```python
recent_turns = chat_handler.get_recent_turns(n=10)
result = detector.check(recent_turns, current_turn=15)

if result.is_hallucinating:
    print(f"Hallucination detected: {result.reason}")
    print(f"Score: {result.score:.3f}")
    print(f"Confidence: {result.confidence:.3f}")
```

#### Class: `DetectionResult`

**Attributes:**
- `is_hallucinating` (bool): Hallucination detected
- `confidence` (float): Detection confidence (0.0 to 1.0)
- `score` (float): Raw detection score (0.0 to 1.0)
- `diagnostics` (Dict): Diagnostic data
- `reason` (str): Human-readable reason

**Methods:**

##### `to_dict()`
```python
def to_dict(self) -> dict
```

Convert result to dictionary.

---

### FlashSummarizer

Lightweight summarization component.

```python
from src.components.flash_summarizer import FlashSummarizer
```

#### Class: `FlashSummarizer`

**Constructor:**
```python
FlashSummarizer(
    config: ModelConfig,
    notepad: ContextNotepad,
    interval_turns: int = 5,
    resummary_interval: int = 3,
    max_summary_tokens: int = 300
)
```

**Methods:**

##### `process_turns()`
```python
def process_turns(
    self,
    turns: List[ConversationTurn],
    current_turn: int
) -> bool
```

Process turns and update notepad if needed.

**Returns:**
- True if summarization was performed

##### `force_resummarize()`
```python
def force_resummarize(self) -> str
```

Force resummarization and return compact context.

**Example:**
```python
compact_context = flash_summarizer.force_resummarize()
chat_handler.restart_with_context(compact_context)
```

---

### ContextNotepad

Append-only context storage.

```python
from src.components.notepad import ContextNotepad, NotepadEntry
```

#### Class: `ContextNotepad`

**Constructor:**
```python
ContextNotepad(context_limit_tokens: int = 2048)
```

**Methods:**

##### `append()`
```python
def append(
    self,
    summary_text: str,
    turn_range: tuple[int, int],
    approx_tokens: int,
    metadata: Optional[dict] = None
) -> NotepadEntry
```

Append a new summary entry.

**Example:**
```python
entry = notepad.append(
    summary_text="User asked about Python, assistant explained basics",
    turn_range=(1, 5),
    approx_tokens=25
)
```

##### `get_compact_context()`
```python
def get_compact_context(self, max_tokens: Optional[int] = None) -> str
```

Get compact context string.

**Example:**
```python
context = notepad.get_compact_context(max_tokens=500)
```

##### `clear()`
```python
def clear(self) -> None
```

Clear all entries.

---

## Adapters

### LLMProviderAdapter

Base adapter interface.

```python
from src.adapters.llm_adapter import LLMProviderAdapter, ModelConfig, create_adapter
```

#### Class: `ModelConfig`

**Attributes:**
```python
@dataclass
class ModelConfig:
    provider: str          # ollama, openai, anthropic
    model: str
    temperature: float = 0.7
    max_tokens: int = 500
    timeout: int = 60
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    additional_params: Dict[str, Any] = None
```

#### Function: `create_adapter()`

```python
def create_adapter(config: ModelConfig) -> LLMProviderAdapter
```

Factory function to create appropriate adapter.

**Example:**
```python
config = ModelConfig(
    provider="ollama",
    model="llama2",
    temperature=0.7
)
adapter = create_adapter(config)
```

#### Class: `LLMProviderAdapter` (Abstract)

**Methods:**

##### `generate()`
```python
@abstractmethod
def generate(
    self,
    prompt: str,
    stream: bool = False,
    **kwargs
) -> str | Iterator[str]
```

##### `generate_with_logprobs()`
```python
@abstractmethod
def generate_with_logprobs(
    self,
    prompt: str,
    **kwargs
) -> tuple[str, List[Dict[str, Any]]]
```

##### `health_check()`
```python
@abstractmethod
def health_check(self) -> bool
```

---

### Provider-Specific Adapters

#### OllamaAdapter

```python
from src.adapters.llm_adapter import OllamaAdapter

config = ModelConfig(
    provider="ollama",
    model="llama2",
    base_url="http://localhost:11434"
)
adapter = OllamaAdapter(config)
```

#### OpenAIAdapter

```python
from src.adapters.llm_adapter import OpenAIAdapter

config = ModelConfig(
    provider="openai",
    model="gpt-3.5-turbo",
    api_key=os.getenv("OPENAI_API_KEY")
)
adapter = OpenAIAdapter(config)
```

#### AnthropicAdapter

```python
from src.adapters.llm_adapter import AnthropicAdapter

config = ModelConfig(
    provider="anthropic",
    model="claude-3-sonnet-20240229",
    api_key=os.getenv("ANTHROPIC_API_KEY")
)
adapter = AnthropicAdapter(config)
```

---

## Configuration

### Loading Configuration

```python
from src.config_loader import load_config, create_orchestrator_config, setup_logging

# Load from default location
config = load_config()

# Load from custom path
config = load_config("my_config.yaml")

# Setup logging
setup_logging(config.logging)

# Create orchestrator config
orch_config = create_orchestrator_config(config)
```

### Configuration Classes

```python
from src.config_loader import (
    HallucinationDelayConfig,
    MainLLMConfig,
    FlashConfig,
    DetectorConfig,
    LoggingConfig
)
```

---

## Utilities

### Logging

```python
import structlog

logger = structlog.get_logger()
logger.info("message", key=value)
logger.warning("warning", context=data)
logger.error("error", error=str(e))
```

**Contextual Logging:**
```python
logger = logger.bind(component="my_component", request_id="123")
logger.info("event")  # Automatically includes component and request_id
```

---

## Examples

### Basic Usage

```python
from src.config_loader import load_config, create_orchestrator_config
from src.orchestrator import HallucinationOrchestrator

# Setup
config = load_config()
orch_config = create_orchestrator_config(config)
orchestrator = HallucinationOrchestrator(orch_config)

# Process messages
messages = ["Hello!", "What is AI?", "Explain machine learning"]

for msg in messages:
    response, detection = orchestrator.process_user_message(msg)
    print(f"User: {msg}")
    print(f"Assistant: {response}")
    
    if detection and detection.is_hallucinating:
        print(f"⚠️ Hallucination: {detection.reason}")
```

### Custom Detection Configuration

```python
from src.components.hallucination_detector import HallucinationDetector
from src.adapters.llm_adapter import ModelConfig

config = ModelConfig(provider="ollama", model="llama2")

detector = HallucinationDetector(
    config=config,
    entropy_threshold=2.0,      # Lower = more sensitive
    enable_entropy=True,
    enable_consistency=True,
    num_consistency_samples=5,  # More samples = higher accuracy
    weights={
        "entropy": 0.7,
        "consistency": 0.3
    }
)
```

### Streaming Responses

```python
# Start streaming
response_gen = orchestrator.chat_handler.generate(
    "Explain Python in detail",
    stream=True
)

# Stream to output
for chunk in response_gen:
    print(chunk, end="", flush=True)

# Post-process after streaming
detection = orchestrator.post_process_turn()
```

---

## Error Handling

```python
try:
    response, detection = orchestrator.process_user_message("Hello")
except Exception as e:
    logger.error("processing_failed", error=str(e))
    # Handle error
```

**Common Exceptions:**
- `ValueError`: Invalid configuration
- `ConnectionError`: Provider unreachable
- `TimeoutError`: Request timeout
- `RuntimeError`: Component initialization failed

---

## Type Hints

The framework provides comprehensive type hints for IDE support:

```python
from typing import List, Dict, Optional, Iterator, Tuple, Any
from src.components.chat_handler import ConversationTurn
from src.components.hallucination_detector import DetectionResult
from src.adapters.llm_adapter import ModelConfig
```

---

For more examples, see the `examples/` directory in the repository.

