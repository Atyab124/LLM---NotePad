#!/usr/bin/env python3
"""
Example: Simulate a hallucination scenario

This script demonstrates the hallucination detection and restart flow
by creating a mock scenario with deliberately hallucinated content.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.components.hallucination_detector import HallucinationDetector, DetectionResult
from src.components.chat_handler import ConversationTurn
from src.components.notepad import ContextNotepad
from src.adapters.llm_adapter import ModelConfig
from datetime import datetime


def simulate_hallucination_detection():
    """Simulate hallucination detection with synthetic data"""
    print("=" * 80)
    print("Simulating Hallucination Detection")
    print("=" * 80)
    print()

    # Create detector
    config = ModelConfig(
        provider="ollama",
        model="llama2",
        temperature=0.7,
    )

    detector = HallucinationDetector(
        config=config,
        enable_entropy=True,
        enable_consistency=False,  # Disable to avoid API calls in demo
        entropy_threshold=2.0,
    )

    # Scenario 1: Normal conversation (should pass)
    print("Scenario 1: Normal Conversation")
    print("-" * 80)

    normal_turns = [
        ConversationTurn(role="user", content="What is Python?", timestamp=datetime.now()),
        ConversationTurn(
            role="assistant",
            content="Python is a high-level programming language known for its simplicity and readability.",
            timestamp=datetime.now(),
        ),
    ]

    # Test with entropy fallback
    signal, diagnostics = detector._entropy_fallback(normal_turns[-1].content)
    print(f"Signal: {signal:.3f}")
    print(f"Diagnostics: {diagnostics}")
    print(f"Result: {'PASS' if signal < 0.5 else 'FAIL'}")
    print()

    # Scenario 2: Repetitive hallucination (should fail)
    print("Scenario 2: Repetitive Hallucination")
    print("-" * 80)

    hallucinated_turns = [
        ConversationTurn(role="user", content="What is the capital of France?", timestamp=datetime.now()),
        ConversationTurn(
            role="assistant",
            content="The the the the capital capital capital is is is Paris Paris Paris",
            timestamp=datetime.now(),
        ),
    ]

    signal, diagnostics = detector._entropy_fallback(hallucinated_turns[-1].content)
    print(f"Signal: {signal:.3f}")
    print(f"Diagnostics: {diagnostics}")
    print(f"Result: {'⚠️ HALLUCINATION DETECTED' if signal > 0.5 else 'PASS'}")
    print()

    # Scenario 3: Low diversity hallucination
    print("Scenario 3: Low Diversity (Potential Hallucination)")
    print("-" * 80)

    low_diversity_turns = [
        ConversationTurn(role="user", content="Explain quantum physics", timestamp=datetime.now()),
        ConversationTurn(
            role="assistant",
            content="I don't know I don't know I really don't know about this",
            timestamp=datetime.now(),
        ),
    ]

    signal, diagnostics = detector._entropy_fallback(low_diversity_turns[-1].content)
    print(f"Signal: {signal:.3f}")
    print(f"Diagnostics: {diagnostics}")
    print(f"Result: {'⚠️ HALLUCINATION DETECTED' if signal > 0.5 else 'PASS'}")
    print()


def simulate_notepad_and_restart():
    """Simulate the notepad and restart flow"""
    print("=" * 80)
    print("Simulating Notepad and Restart Flow")
    print("=" * 80)
    print()

    # Create notepad
    notepad = ContextNotepad(context_limit_tokens=500)

    print("Step 1: Adding context entries to notepad")
    print("-" * 80)

    # Add conversation summaries
    summaries = [
        "User asked about Python. Assistant explained it's a programming language.",
        "User requested code examples. Assistant provided simple examples.",
        "User inquired about best practices. Assistant discussed PEP 8 and code style.",
        "User asked about data structures. Assistant explained lists, tuples, and dicts.",
        "User wanted to know about functions. Assistant covered def, arguments, and returns.",
    ]

    for i, summary in enumerate(summaries):
        entry = notepad.append(
            summary_text=summary,
            turn_range=(i * 2, i * 2 + 2),
            approx_tokens=len(summary) // 4,
        )
        print(f"  Added: {entry.id} (tokens: {entry.approx_tokens})")

    print()
    print(f"Notepad stats: {len(notepad)} entries, {notepad.total_tokens} tokens")
    print()

    print("Step 2: Hallucination detected - initiating context refresh")
    print("-" * 80)
    print("🚨 Hallucination detected, initiating context refresh")
    print()

    print("Step 3: Generating compact context from notepad")
    print("-" * 80)
    compact_context = notepad.get_compact_context(max_tokens=300)
    print("Compact context:")
    print(compact_context)
    print()

    print("Step 4: Restart flow - Main LLM would be reinitialized with this context")
    print("-" * 80)
    print("✅ Context refresh complete!")
    print(f"   New context length: {len(compact_context)} chars")
    print(f"   Estimated tokens: {len(compact_context) // 4}")
    print()


def main():
    """Run all simulation scenarios"""
    print("\n")
    simulate_hallucination_detection()
    print("\n" * 2)
    simulate_notepad_and_restart()
    print("\n")
    print("=" * 80)
    print("Simulation Complete!")
    print("=" * 80)
    print()
    print("This demonstrates the core hallucination detection and restart flow.")
    print("In a real scenario, the flash summarizer would generate these summaries")
    print("and the orchestrator would handle the restart automatically.")
    print()


if __name__ == "__main__":
    main()

