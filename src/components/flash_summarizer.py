"""
Flash Summarizer Component

Periodically consumes conversation turns and maintains the context notepad.
"""

from typing import List
import structlog
from src.adapters.flash_adapter import FlashSummarizerAdapter
from src.adapters.llm_adapter import ModelConfig
from src.components.notepad import ContextNotepad
from src.components.chat_handler import ConversationTurn

logger = structlog.get_logger()


class FlashSummarizer:
    """
    Flash summarizer component that periodically generates summaries
    and maintains the context notepad.
    """

    def __init__(
        self,
        config: ModelConfig,
        notepad: ContextNotepad,
        interval_turns: int = 5,
        resummary_interval: int = 3,
        max_summary_tokens: int = 300,
    ):
        """
        Initialize flash summarizer.

        Args:
            config: Model configuration for flash LLM
            notepad: Context notepad to maintain
            interval_turns: Summarize every N turns
            resummary_interval: Resummarize every N intervals
            max_summary_tokens: Maximum tokens per summary
        """
        self.config = config
        self.notepad = notepad
        self.interval_turns = interval_turns
        self.resummary_interval = resummary_interval
        self.max_summary_tokens = max_summary_tokens

        self.adapter = FlashSummarizerAdapter(config, max_summary_tokens)
        self.logger = logger.bind(component="flash_summarizer")

        self.last_summarized_turn = 0
        self.interval_counter = 0

    def should_summarize(self, current_turn: int) -> bool:
        """
        Check if we should run summarization based on current turn.

        Args:
            current_turn: Current conversation turn number

        Returns:
            True if summarization should run
        """
        turns_since_last = current_turn - self.last_summarized_turn
        return turns_since_last >= self.interval_turns

    def should_resummarize(self) -> bool:
        """
        Check if we should run full resummarization.

        Returns:
            True if resummarization should run
        """
        return self.interval_counter > 0 and self.interval_counter % self.resummary_interval == 0

    def process_turns(
        self, turns: List[ConversationTurn], current_turn: int
    ) -> bool:
        """
        Process recent conversation turns and update notepad if needed.

        Args:
            turns: Recent conversation turns to process
            current_turn: Current turn number

        Returns:
            True if summarization was performed
        """
        if not self.should_summarize(current_turn):
            return False

        # Get turns since last summarization
        recent_turns = [
            t
            for t in turns
            if t.role in ["user", "assistant"] and t.metadata.get("turn", 0) > self.last_summarized_turn
        ]

        if not recent_turns:
            self.logger.debug("flash_no_turns_to_summarize", current_turn=current_turn)
            return False

        try:
            self.logger.info(
                "flash_summarize_start",
                current_turn=current_turn,
                num_turns=len(recent_turns),
            )

            # Convert turns to dict format for adapter
            turn_dicts = [turn.to_dict() for turn in recent_turns]

            # Generate summary
            self.logger.info("flash_model_initiated", mode="auto_summarize")
            summary = self.adapter.summarize(turn_dicts, self.max_summary_tokens)
            self.logger.info(
                "flash_model_execution_complete",
                mode="auto_summarize",
                summary_length=len(summary),
            )

            # Calculate turn range
            turn_numbers = [t.metadata.get("turn", 0) for t in recent_turns if t.metadata.get("turn")]
            turn_range = (min(turn_numbers), max(turn_numbers)) if turn_numbers else (current_turn, current_turn)

            # Estimate tokens
            approx_tokens = len(summary) // 4

            # Append to notepad
            entry = self.notepad.append(
                summary_text=summary,
                turn_range=turn_range,
                approx_tokens=approx_tokens,
                metadata={"interval": self.interval_counter},
            )

            self.last_summarized_turn = current_turn
            self.interval_counter += 1

            self.logger.info(
                "flash_summarize_complete",
                entry_id=entry.id,
                turn_range=turn_range,
                tokens=approx_tokens,
            )

            # Check if we should resummarize
            if self.should_resummarize():
                self._run_resummarization()

            return True

        except Exception as e:
            self.logger.error("flash_summarize_failed", error=str(e), current_turn=current_turn)
            return False

    def manual_summarize(
        self, turns: List[ConversationTurn]
    ) -> bool:
        """
        Manually summarize provided turns without affecting automated counters
        or last_summarized_turn. Appends summary to the notepad.

        Args:
            turns: Conversation turns to summarize (e.g., last interval chunk)

        Returns:
            True if a summary was created
        """
        if not turns:
            self.logger.debug("flash_manual_no_turns")
            return False

        try:
            self.logger.info(
                "flash_manual_summarize_start",
                num_turns=len(turns),
            )

            turn_dicts = [turn.to_dict() for turn in turns]

            self.logger.info("flash_model_initiated", mode="manual_summarize")
            summary = self.adapter.summarize(turn_dicts, self.max_summary_tokens)
            self.logger.info(
                "flash_model_execution_complete",
                mode="manual_summarize",
                summary_length=len(summary),
            )

            # Determine a reasonable turn range from the provided turns
            turn_numbers = [t.metadata.get("turn", 0) for t in turns if t.metadata.get("turn")]
            turn_range = (
                (min(turn_numbers), max(turn_numbers)) if turn_numbers else (0, 0)
            )

            approx_tokens = len(summary) // 4

            entry = self.notepad.append(
                summary_text=summary,
                turn_range=turn_range,
                approx_tokens=approx_tokens,
                metadata={"type": "manual"},
            )

            self.logger.info(
                "flash_manual_summarize_complete",
                entry_id=entry.id,
                turn_range=turn_range,
                tokens=approx_tokens,
            )

            # Do NOT update last_summarized_turn or interval counters
            return True

        except Exception as e:
            self.logger.error("flash_manual_summarize_failed", error=str(e))
            return False

    def _run_resummarization(self):
        """
        Run full resummarization of the notepad.
        This replaces all entries with a single compact summary.
        """
        try:
            self.logger.info(
                "flash_resummarize_start", num_entries=len(self.notepad)
            )

            # Get all summaries (newest first)
            all_summaries = self.notepad.get_all_summaries(newest_first=True)

            if not all_summaries:
                self.logger.debug("flash_no_entries_to_resummarize")
                return

            # Generate compact resummarization
            self.logger.info("flash_model_initiated", mode="auto_resummarize")
            compact_context = self.adapter.resummarize(
                all_summaries, max_tokens=self.notepad.context_limit_tokens
            )
            self.logger.info(
                "flash_model_execution_complete",
                mode="auto_resummarize",
                summary_length=len(compact_context),
            )

            # Get the overall turn range
            if self.notepad.entries:
                min_turn = min(e.turn_range[0] for e in self.notepad.entries)
                max_turn = max(e.turn_range[1] for e in self.notepad.entries)
                turn_range = (min_turn, max_turn)
            else:
                turn_range = (0, 0)

            # Clear notepad and add single resummarized entry
            old_entry_count = len(self.notepad)
            self.notepad.clear()

            approx_tokens = len(compact_context) // 4
            entry = self.notepad.append(
                summary_text=compact_context,
                turn_range=turn_range,
                approx_tokens=approx_tokens,
                metadata={"type": "resummarization", "interval": self.interval_counter},
            )

            self.logger.info(
                "flash_resummarize_complete",
                entry_id=entry.id,
                old_entries=old_entry_count,
                new_tokens=approx_tokens,
            )

        except Exception as e:
            self.logger.error("flash_resummarize_failed", error=str(e))

    def force_resummarize(self) -> str:
        """
        Force a resummarization and return the compact context.
        Used during hallucination restart flow.

        Returns:
            Compact context string
        """
        self.logger.info("flash_force_resummarize_triggered")

        all_summaries = self.notepad.get_all_summaries(newest_first=True)

        if not all_summaries:
            return "No context available."

        try:
            self.logger.info("flash_model_initiated", mode="manual_resummarize")
            compact_context = self.adapter.resummarize(
                all_summaries, max_tokens=self.notepad.context_limit_tokens
            )
            self.logger.info(
                "flash_model_execution_complete",
                mode="manual_resummarize",
                summary_length=len(compact_context),
            )
            self.logger.info(
                "flash_force_resummarize_complete",
                compact_length=len(compact_context),
            )
            return compact_context

        except Exception as e:
            self.logger.error("flash_force_resummarize_failed", error=str(e))
            # Fallback: return raw notepad context
            return self.notepad.get_compact_context()

    def get_stats(self) -> dict:
        """Get flash summarizer statistics"""
        return {
            "last_summarized_turn": self.last_summarized_turn,
            "interval_counter": self.interval_counter,
            "intervals_until_resummarize": self.resummary_interval - (self.interval_counter % self.resummary_interval),
            "notepad_stats": self.notepad.get_stats(),
        }

    def __repr__(self) -> str:
        return (
            f"FlashSummarizer(interval={self.interval_turns}, "
            f"resummary={self.resummary_interval}, notepad={len(self.notepad)})"
        )

