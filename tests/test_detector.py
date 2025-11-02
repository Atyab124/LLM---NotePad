"""
Tests for Hallucination Detector
"""

import pytest
from src.components.hallucination_detector import HallucinationDetector, DetectionResult
from src.components.chat_handler import ConversationTurn
from src.adapters.llm_adapter import ModelConfig
from datetime import datetime


@pytest.fixture
def detector_config():
    """Create a test detector configuration"""
    return ModelConfig(
        provider="ollama",
        model="llama2",
        temperature=0.7,
        max_tokens=100,
    )


@pytest.fixture
def detector(detector_config):
    """Create a hallucination detector instance"""
    return HallucinationDetector(
        config=detector_config,
        interval_turns=3,
        entropy_threshold=2.5,
        consistency_threshold=0.7,
        enable_entropy=True,
        enable_consistency=False,  # Disable to avoid actual API calls
        weights={"entropy": 1.0},
    )


def test_detector_initialization(detector):
    """Test detector initializes correctly"""
    assert detector.interval_turns == 3
    assert detector.entropy_threshold == 2.5
    assert detector.enable_entropy is True
    assert detector.detection_count == 0
    assert detector.alert_count == 0


def test_should_check(detector):
    """Test should_check logic"""
    # Should check on interval
    assert detector.should_check(3) is True
    assert detector.should_check(6) is True

    # Should not check before interval
    detector.last_checked_turn = 3
    assert detector.should_check(4) is False
    assert detector.should_check(5) is False
    assert detector.should_check(6) is True


def test_entropy_fallback():
    """Test entropy fallback method"""
    config = ModelConfig(provider="ollama", model="test")
    detector = HallucinationDetector(config=config, enable_consistency=False)

    # Test with repetitive text (should have high signal)
    repetitive = "test test test test test test"
    signal, diagnostics = detector._entropy_fallback(repetitive)
    assert signal > 0.5  # Should detect repetition
    assert diagnostics["method"] == "fallback_diversity"

    # Test with diverse text (should have low signal)
    diverse = "the quick brown fox jumps over lazy dog"
    signal, diagnostics = detector._entropy_fallback(diverse)
    assert signal < 0.5  # Should not detect hallucination
    assert diagnostics["method"] == "fallback_diversity"


def test_measure_consistency():
    """Test consistency measurement"""
    config = ModelConfig(provider="ollama", model="test")
    detector = HallucinationDetector(config=config)

    # Test identical responses (high consistency)
    identical = ["This is a test response", "This is a test response"]
    consistency = detector._measure_consistency(identical)
    assert consistency == 1.0

    # Test completely different responses (low consistency)
    different = ["apple banana orange", "cat dog elephant"]
    consistency = detector._measure_consistency(different)
    assert consistency < 0.3

    # Test similar responses (medium consistency)
    similar = ["The cat sat on the mat", "The cat sits on a mat"]
    consistency = detector._measure_consistency(similar)
    assert 0.3 < consistency < 0.9


def test_generate_prompt_mutations():
    """Test prompt mutation generation"""
    config = ModelConfig(provider="ollama", model="test")
    detector = HallucinationDetector(config=config)

    prompt = "What is the capital of France?"
    mutations = detector._generate_prompt_mutations(prompt)

    assert len(mutations) >= 3
    assert prompt in mutations  # Original should be included
    assert any("Please" in m for m in mutations)  # Should have variations


def test_aggregate_signals():
    """Test signal aggregation"""
    config = ModelConfig(provider="ollama", model="test")
    detector = HallucinationDetector(
        config=config, weights={"entropy": 0.6, "consistency": 0.4}
    )

    # Test with both signals
    signals = {"entropy": 0.8, "consistency": 0.6}
    score = detector._aggregate_signals(signals)
    expected = (0.8 * 0.6 + 0.6 * 0.4) / (0.6 + 0.4)
    assert abs(score - expected) < 0.01

    # Test with single signal
    signals = {"entropy": 0.5}
    score = detector._aggregate_signals(signals)
    assert score == 0.5


def test_generate_reason():
    """Test reason generation"""
    config = ModelConfig(provider="ollama", model="test")
    detector = HallucinationDetector(config=config)

    # Low score
    reason = detector._generate_reason({"entropy": 0.2}, 0.2)
    assert "consistent" in reason.lower() or "confident" in reason.lower()

    # High score
    reason = detector._generate_reason({"entropy": 0.9, "consistency": 0.8}, 0.85)
    assert "high" in reason.lower() and "risk" in reason.lower()


def test_detection_result():
    """Test DetectionResult dataclass"""
    result = DetectionResult(
        is_hallucinating=True,
        confidence=0.85,
        score=0.75,
        diagnostics={"entropy": 0.9},
        reason="High uncertainty detected",
    )

    result_dict = result.to_dict()
    assert result_dict["is_hallucinating"] is True
    assert result_dict["confidence"] == 0.85
    assert result_dict["score"] == 0.75
    assert "entropy" in result_dict["diagnostics"]


def test_detector_stats(detector):
    """Test detector statistics"""
    stats = detector.get_stats()

    assert "detection_count" in stats
    assert "alert_count" in stats
    assert "alert_rate" in stats
    assert "enabled_methods" in stats
    assert stats["enabled_methods"]["entropy"] is True


def test_synthetic_hallucination_detection():
    """
    Integration test: Detector should flag synthetic hallucination outputs.
    This tests the entropy fallback with clearly hallucinated text.
    """
    config = ModelConfig(provider="ollama", model="test")
    detector = HallucinationDetector(
        config=config,
        enable_entropy=True,
        enable_consistency=False,
        entropy_threshold=2.0,
    )

    # Create conversation turns with hallucinated response
    turns = [
        ConversationTurn(
            role="user", content="What is 2+2?", timestamp=datetime.now()
        ),
        ConversationTurn(
            role="assistant",
            content="I I I I don't don't know know know",  # Repetitive hallucination
            timestamp=datetime.now(),
        ),
    ]

    # This won't actually run detection since it requires API calls,
    # but we can test the entropy fallback directly
    repetitive_output = "I I I I don't don't know know know"
    signal, diagnostics = detector._entropy_fallback(repetitive_output)

    # Should detect high hallucination signal due to repetition
    assert signal > 0.5
    assert diagnostics["unique_ratio"] < 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

