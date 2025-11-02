#!/usr/bin/env python3
"""
Example: Run Hallucination Delay Framework with local Ollama

This script demonstrates using the framework with a local Ollama instance.

Prerequisites:
1. Install Ollama: https://ollama.ai
2. Pull a model: ollama pull llama2
3. Run this script: python examples/run_local_ollama.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config_loader import load_config, create_orchestrator_config, setup_logging
from src.orchestrator import HallucinationOrchestrator


def main():
    """Run a simple conversation with hallucination detection"""
    print("=" * 80)
    print("Hallucination Delay Framework - Local Ollama Example")
    print("=" * 80)
    print()

    # Load configuration
    print("Loading configuration...")
    config = load_config()
    setup_logging(config.logging)

    # Create orchestrator
    print(f"Initializing orchestrator with model: {config.main.model}")
    orch_config = create_orchestrator_config(config)
    orchestrator = HallucinationOrchestrator(orch_config)

    print()
    print("Orchestrator initialized!")
    print(f"  Main Model: {config.main.model} ({config.main.provider})")
    print(f"  Flash Model: {config.flash.model} ({config.flash.provider})")
    print(f"  Detection interval: every {config.detector.interval_turns} turns")
    print(f"  Flash interval: every {config.flash.interval_turns} turns")
    print()

    # Example conversation
    print("=" * 80)
    print("Starting example conversation...")
    print("=" * 80)
    print()

    test_messages = [
        "Hello! Can you tell me about Python programming?",
        "What are some good practices for writing clean code?",
        "Can you explain what a decorator is?",
        "Tell me about the history of the Python language.",
        "What's the difference between a list and a tuple?",
    ]

    for i, message in enumerate(test_messages, 1):
        print(f"\n{'=' * 80}")
        print(f"Turn {i}: USER")
        print(f"{'=' * 80}")
        print(message)
        print()

        # Process message
        try:
            response, detection = orchestrator.process_user_message(
                message, stream=False
            )

            print(f"{'=' * 80}")
            print(f"Turn {i}: ASSISTANT")
            print(f"{'=' * 80}")
            print(response)
            print()

            # Show detection results if available
            if detection:
                print(f"{'~' * 80}")
                print("DETECTION RESULTS:")
                print(f"  Hallucinating: {detection.is_hallucinating}")
                print(f"  Score: {detection.score:.3f}")
                print(f"  Confidence: {detection.confidence:.3f}")
                print(f"  Reason: {detection.reason}")
                print(f"{'~' * 80}")
                print()

                if detection.is_hallucinating:
                    print("⚠️  HALLUCINATION DETECTED - Context refresh initiated!")
                    print()

        except Exception as e:
            print(f"Error processing message: {e}")
            print()

    # Show final status
    print("\n" + "=" * 80)
    print("FINAL SESSION STATUS")
    print("=" * 80)

    status = orchestrator.get_system_status()
    print(f"Total turns: {status['session']['total_turns']}")
    print(f"Restarts: {status['session']['restart_count']}")
    print(f"Notepad entries: {status['notepad']['total_entries']}")
    print(f"Notepad tokens: {status['notepad']['total_tokens']}")
    print(f"Detection runs: {status['detector']['detection_count']}")
    print(f"Detection alerts: {status['detector']['alert_count']}")
    print()

    print("Example complete!")


if __name__ == "__main__":
    main()

