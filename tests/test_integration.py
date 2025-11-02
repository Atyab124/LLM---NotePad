"""
Integration tests for the Hallucination Delay Framework
"""

import pytest
from src.config_loader import load_config, create_orchestrator_config
from src.orchestrator import HallucinationOrchestrator, OrchestratorConfig
from src.adapters.llm_adapter import ModelConfig
from src.components.notepad import ContextNotepad


@pytest.fixture
def test_orchestrator_config():
    """Create a test orchestrator configuration"""
    main_config = ModelConfig(
        provider="ollama",
        model="llama2",
        temperature=0.7,
        max_tokens=500,
    )

    flash_config = ModelConfig(
        provider="ollama",
        model="llama2",
        temperature=0.3,
        max_tokens=300,
    )

    detector_config = ModelConfig(
        provider="ollama",
        model="llama2",
        temperature=0.7,
        max_tokens=100,
    )

    return OrchestratorConfig(
        main_config=main_config,
        flash_config=flash_config,
        detector_config=detector_config,
        system_prompt="You are a test assistant.",
        flash_interval_turns=3,
        flash_resummary_interval=2,
        flash_max_summary_tokens=200,
        flash_context_limit=1024,
        detector_interval_turns=2,
        detector_entropy_threshold=2.5,
        detector_enable_entropy=True,
        detector_enable_consistency=False,  # Disable to avoid API calls
        max_restarts_allowed=5,
    )


def test_config_loading():
    """Test configuration loading from YAML"""
    config = load_config()

    assert config is not None
    assert config.main.model is not None
    assert config.flash.model is not None
    assert config.detector.interval_turns >= 1
    assert config.logging.level in ["DEBUG", "INFO", "WARNING", "ERROR"]


def test_orchestrator_config_creation():
    """Test creating orchestrator config from loaded config"""
    config = load_config()
    orch_config = create_orchestrator_config(config)

    assert orch_config.main_config.provider == config.main.provider
    assert orch_config.flash_config.model == config.flash.model
    assert orch_config.flash_interval_turns == config.flash.interval_turns
    assert orch_config.detector_interval_turns == config.detector.interval_turns


def test_orchestrator_initialization(test_orchestrator_config):
    """Test orchestrator initializes correctly"""
    orchestrator = HallucinationOrchestrator(test_orchestrator_config)

    assert orchestrator is not None
    assert orchestrator.chat_handler is not None
    assert orchestrator.flash_summarizer is not None
    assert orchestrator.hallucination_detector is not None
    assert orchestrator.notepad is not None
    assert orchestrator.restart_count == 0
    assert orchestrator.total_turns == 0


def test_orchestrator_status(test_orchestrator_config):
    """Test getting orchestrator status"""
    orchestrator = HallucinationOrchestrator(test_orchestrator_config)
    status = orchestrator.get_system_status()

    assert "session" in status
    assert "chat" in status
    assert "flash" in status
    assert "detector" in status
    assert "notepad" in status

    assert status["session"]["total_turns"] == 0
    assert status["session"]["restart_count"] == 0


def test_orchestrator_reset(test_orchestrator_config):
    """Test orchestrator reset"""
    orchestrator = HallucinationOrchestrator(test_orchestrator_config)

    # Simulate some activity
    orchestrator.total_turns = 10
    orchestrator.restart_count = 2
    orchestrator.notepad.append("Test", (1, 5), 50)

    # Reset
    orchestrator.reset()

    assert orchestrator.total_turns == 0
    assert orchestrator.restart_count == 0
    assert len(orchestrator.notepad) == 0


def test_notepad_integration():
    """Test notepad integration with flash summarizer"""
    notepad = ContextNotepad(context_limit_tokens=1000)

    # Add entries
    for i in range(5):
        notepad.append(
            summary_text=f"Summary of turns {i*5}-{i*5+5}",
            turn_range=(i * 5, i * 5 + 5),
            approx_tokens=100,
        )

    assert len(notepad) == 5
    assert notepad.total_tokens == 500

    # Get compact context
    context = notepad.get_compact_context()
    assert len(context) > 0
    assert "Summary" in context


def test_orchestrator_components_coordination(test_orchestrator_config):
    """Test that orchestrator components are properly coordinated"""
    orchestrator = HallucinationOrchestrator(test_orchestrator_config)

    # Verify all components share the same notepad
    assert orchestrator.flash_summarizer.notepad is orchestrator.notepad

    # Verify components use correct configs
    assert orchestrator.chat_handler.config.model == test_orchestrator_config.main_config.model
    assert (
        orchestrator.flash_summarizer.config.model
        == test_orchestrator_config.flash_config.model
    )


def test_restart_flow_preparation(test_orchestrator_config):
    """Test the restart flow components without actual LLM calls"""
    orchestrator = HallucinationOrchestrator(test_orchestrator_config)

    # Add some notepad entries
    orchestrator.notepad.append("Context 1", (1, 5), 50)
    orchestrator.notepad.append("Context 2", (6, 10), 50)

    # Get compact context (this is what would be used in restart)
    compact_context = orchestrator.notepad.get_compact_context()
    assert len(compact_context) > 0

    # Verify restart components are ready
    assert orchestrator.restart_count < orchestrator.config.max_restarts_allowed


def test_flash_notepad_token_limit_enforcement():
    """Test that flash summarizer respects notepad token limits"""
    notepad = ContextNotepad(context_limit_tokens=500)

    # Add entries that exceed limit
    for i in range(10):
        notepad.append(
            summary_text=f"Large summary {i}" * 20,
            turn_range=(i * 5, (i + 1) * 5),
            approx_tokens=100,
        )

    # Notepad should have trimmed to stay under limit
    assert notepad.total_tokens <= 500

    # Recent entries should be prioritized
    summaries = notepad.get_all_summaries(newest_first=True)
    assert "summary 9" in summaries[0].lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

