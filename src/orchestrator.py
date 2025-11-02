"""
Orchestrator - Multi-Agent Coordination

Coordinates the three main components (ChatHandler, FlashSummarizer, HallucinationDetector)
in a Strands-inspired agent pattern with periodic execution and restart capability.
"""

from typing import Optional, Dict, Any
import structlog
from dataclasses import dataclass
from datetime import datetime

from src.adapters.llm_adapter import ModelConfig
from src.components.chat_handler import ChatHandler
from src.components.flash_summarizer import FlashSummarizer
from src.components.hallucination_detector import HallucinationDetector, DetectionResult
from src.components.notepad import ContextNotepad

logger = structlog.get_logger()


@dataclass
class OrchestratorConfig:
    """Configuration for orchestrator"""

    main_config: ModelConfig
    flash_config: ModelConfig
    detector_config: ModelConfig
    system_prompt: str
    flash_interval_turns: int = 5
    flash_resummary_interval: int = 3
    flash_max_summary_tokens: int = 300
    flash_context_limit: int = 2048
    detector_interval_turns: int = 3
    detector_entropy_threshold: float = 2.5
    detector_consistency_threshold: float = 0.7
    detector_enable_entropy: bool = True
    detector_enable_consistency: bool = True
    detector_weights: Dict[str, float] = None
    max_restarts_allowed: int = 10


class HallucinationOrchestrator:
    """
    Main orchestrator coordinating chat, flash summarization, and hallucination detection.
    
    Implements a Strands-inspired pattern where three agents run in coordination:
    - ChatHandler: Main conversation agent
    - FlashSummarizer: Periodic summarization agent
    - HallucinationDetector: Monitoring agent
    """

    def __init__(self, config: OrchestratorConfig):
        """
        Initialize orchestrator with configuration.

        Args:
            config: Orchestrator configuration
        """
        self.config = config
        self.logger = logger.bind(component="orchestrator")

        # Initialize notepad (shared state)
        self.notepad = ContextNotepad(
            context_limit_tokens=config.flash_context_limit
        )

        # Initialize components
        self._initialize_components()

        # Tracking
        self.restart_count = 0
        self.total_turns = 0
        self.session_start = datetime.now()

        self.logger.info(
            "orchestrator_initialized",
            main_model=config.main_config.model,
            flash_model=config.flash_config.model,
        )

    def _initialize_components(self):
        """Initialize or reinitialize all components"""
        # Get compact context if notepad has entries
        initial_context = None
        if len(self.notepad) > 0:
            initial_context = self.notepad.get_compact_context()

        # Chat handler (main LLM)
        self.chat_handler = ChatHandler(
            config=self.config.main_config,
            system_prompt=self.config.system_prompt,
            initial_context=initial_context,
        )

        # Flash summarizer
        self.flash_summarizer = FlashSummarizer(
            config=self.config.flash_config,
            notepad=self.notepad,
            interval_turns=self.config.flash_interval_turns,
            resummary_interval=self.config.flash_resummary_interval,
            max_summary_tokens=self.config.flash_max_summary_tokens,
        )

        # Hallucination detector
        detector_weights = self.config.detector_weights or {"entropy": 0.6, "consistency": 0.4}
        self.hallucination_detector = HallucinationDetector(
            config=self.config.detector_config,
            interval_turns=self.config.detector_interval_turns,
            entropy_threshold=self.config.detector_entropy_threshold,
            consistency_threshold=self.config.detector_consistency_threshold,
            enable_entropy=self.config.detector_enable_entropy,
            enable_consistency=self.config.detector_enable_consistency,
            weights=detector_weights,
        )

        self.logger.info("orchestrator_components_initialized")

    def process_user_message(
        self, user_message: str, stream: bool = False
    ) -> tuple[object, Optional[DetectionResult]]:
        """
        Process a user message through the full pipeline.

        Args:
            user_message: User's input message
            stream: Whether to stream the response

        Returns:
            Tuple of (response, detection_result)
            If streaming, response is empty string and actual response is streamed
        """
        self.total_turns += 1

        self.logger.info(
            "orchestrator_process_start",
            turn=self.total_turns,
            message_preview=user_message[:100],
        )

        # Step 1: Generate main LLM response
        response = self.chat_handler.generate(user_message, stream=stream)

        # If streaming, return the generator to the caller
        if stream:
            self.logger.info("orchestrator_streaming_response")
            # Caller must iterate response (generator) and then call post_process_turn
            return response, None

        # Step 2: Run flash summarization (if interval reached)
        if self.flash_summarizer.should_summarize(self.total_turns):
            all_turns = self.chat_handler.turns
            self.flash_summarizer.process_turns(all_turns, self.total_turns)

        # Step 3: Run hallucination detection (if interval reached)
        detection_result = None
        if self.hallucination_detector.should_check(self.total_turns):
            recent_turns = self.chat_handler.get_recent_turns(n=10)
            detection_result = self.hallucination_detector.check(
                recent_turns, self.total_turns
            )

            # Step 4: Handle hallucination if detected
            if detection_result.is_hallucinating:
                self._handle_hallucination_detected(detection_result)

        self.logger.info(
            "orchestrator_process_complete",
            turn=self.total_turns,
            hallucination_detected=detection_result.is_hallucinating if detection_result else False,
        )

        return response, detection_result

    def post_process_turn(self) -> Optional[DetectionResult]:
        """
        Run post-processing after a streamed turn completes.
        This includes flash summarization and hallucination detection.

        Returns:
            DetectionResult if detection ran, None otherwise
        """
        self.logger.info("orchestrator_post_process_start", turn=self.total_turns)

        # Run flash summarization if needed
        if self.flash_summarizer.should_summarize(self.total_turns):
            all_turns = self.chat_handler.turns
            self.flash_summarizer.process_turns(all_turns, self.total_turns)

        # Run hallucination detection if needed
        detection_result = None
        if self.hallucination_detector.should_check(self.total_turns):
            recent_turns = self.chat_handler.get_recent_turns(n=10)
            detection_result = self.hallucination_detector.check(
                recent_turns, self.total_turns
            )

            # Handle hallucination if detected
            if detection_result.is_hallucinating:
                self._handle_hallucination_detected(detection_result)

        return detection_result

    def _handle_hallucination_detected(self, detection_result: DetectionResult):
        """
        Handle hallucination detection by initiating context refresh.

        Args:
            detection_result: Detection result with diagnostics
        """
        self.logger.warning(
            "orchestrator_hallucination_detected",
            turn=self.total_turns,
            score=detection_result.score,
            reason=detection_result.reason,
        )

        # Check restart limit
        if self.restart_count >= self.config.max_restarts_allowed:
            self.logger.error(
                "orchestrator_max_restarts_reached",
                restart_count=self.restart_count,
                limit=self.config.max_restarts_allowed,
            )
            return

        # Print the key message (for UI/logging visibility)
        print("\n🚨 Hallucination detected, initiating context refresh\n")
        self.logger.warning(
            "HALLUCINATION_DETECTED_INITIATING_CONTEXT_REFRESH",
            detection=detection_result.to_dict(),
        )

        # Force resummarization of notepad
        compact_context = self.flash_summarizer.force_resummarize()

        self.logger.info(
            "orchestrator_compact_context_generated",
            context_length=len(compact_context),
        )

        # Restart chat handler with compact context
        self.logger.info("llm_refresh_initiated", reason="hallucination_detected")
        self.chat_handler.restart_with_context(compact_context)
        self.logger.info("llm_refresh_complete")

        self.restart_count += 1

        self.logger.warning(
            "orchestrator_restart_complete",
            restart_count=self.restart_count,
            compact_context_preview=compact_context[:200],
        )

        print(f"✅ Context refresh complete (restart #{self.restart_count})\n")

    def get_system_status(self) -> Dict[str, Any]:
        """
        Get comprehensive system status.

        Returns:
            Dictionary with status information
        """
        return {
            "session": {
                "start_time": self.session_start.isoformat(),
                "total_turns": self.total_turns,
                "restart_count": self.restart_count,
                "max_restarts": self.config.max_restarts_allowed,
            },
            "chat": self.chat_handler.get_stats(),
            "flash": self.flash_summarizer.get_stats(),
            "detector": self.hallucination_detector.get_stats(),
            "notepad": self.notepad.get_stats(),
        }

    def reset(self):
        """Reset the orchestrator to initial state"""
        self.logger.info("orchestrator_reset_initiated")

        # Clear notepad
        self.notepad.clear()

        # Reinitialize components
        self._initialize_components()

        # Reset counters
        self.restart_count = 0
        self.total_turns = 0
        self.session_start = datetime.now()

        self.logger.info("orchestrator_reset_complete")

    # -------------------- Manual Controls --------------------
    def manual_summarize(self) -> bool:
        """
        Manually run a summarization of the entire conversation history
        without affecting automated counters.

        Returns:
            True if a manual summary was created
        """
        # Use the entire history of user/assistant turns
        all_turns = [t for t in self.chat_handler.turns if t.role in ["user", "assistant"]]
        if not all_turns:
            return False

        return self.flash_summarizer.manual_summarize(all_turns)

    def manual_resummarize(self) -> str:
        """
        Manually force a resummarization of the notepad without affecting
        automated counters. Returns the compact context string.
        """
        return self.flash_summarizer.force_resummarize()

    def __repr__(self) -> str:
        return (
            f"HallucinationOrchestrator(turns={self.total_turns}, "
            f"restarts={self.restart_count}, notepad_entries={len(self.notepad)})"
        )

