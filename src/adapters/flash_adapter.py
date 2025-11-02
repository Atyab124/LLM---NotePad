"""
Flash Summarizer Adapter

Lightweight, stateless summarizer for maintaining compact context notepad.
"""

from typing import List
from src.adapters.llm_adapter import LLMProviderAdapter, ModelConfig, create_adapter
import structlog

logger = structlog.get_logger()


class FlashSummarizerAdapter:
    """
    Flash summarizer adapter for lightweight, stateless summarization.
    Uses small/fast models optimized for quick summarization.
    """

    # Prompt templates for summarization
    SUMMARIZE_PROMPT = """You are a concise factual summarizer. Given the following chat turns (most recent first), produce a short factual summary focused on the facts, actions, and state required to continue the conversation.

Output must be ≤ {max_tokens} tokens and must NOT include speculation or chain-of-thought. Focus only on concrete facts, user requests, and system responses.

Chat turns:
{turns_text}

Factual summary:"""

    RESUMMARIZE_PROMPT = """You are a concise factual summarizer. Given the following context notepad entries (most recent first), produce a compact resummarization that preserves all critical facts while staying under {max_tokens} tokens.

Prioritize recent information if the limit is reached. Do NOT add speculation or reasoning - only facts.

Notepad entries:
{notepad_text}

Compact resummarization:"""

    def __init__(self, config: ModelConfig, max_summary_tokens: int = 300):
        """
        Initialize flash summarizer.

        Args:
            config: Model configuration for flash LLM
            max_summary_tokens: Maximum tokens per summary
        """
        self.config = config
        self.max_summary_tokens = max_summary_tokens
        self.adapter: LLMProviderAdapter = create_adapter(config)
        self.logger = logger.bind(component="flash_summarizer", model=config.model)

        # Verify flash model is healthy
        if not self.adapter.health_check():
            self.logger.warning(
                "flash_health_check_failed",
                message="Flash model may not be available",
            )

    def summarize(self, turns: List[dict], max_tokens: int = None) -> str:
        """
        Summarize a list of conversation turns into a compact factual summary.
        This is a stateless operation - the flash model doesn't retain context.

        Args:
            turns: List of conversation turns, each with 'role' and 'content'
            max_tokens: Maximum tokens for summary (defaults to self.max_summary_tokens)

        Returns:
            Compact factual summary string
        """
        max_tokens = max_tokens or self.max_summary_tokens

        # Format turns as text
        turns_text = "\n\n".join(
            [f"{turn.get('role', 'unknown').upper()}: {turn.get('content', '')}" for turn in turns]
        )

        # Create prompt
        prompt = self.SUMMARIZE_PROMPT.format(
            max_tokens=max_tokens, turns_text=turns_text
        )

        try:
            self.logger.info(
                "flash_summarize_start", num_turns=len(turns), max_tokens=max_tokens
            )

            # Generate summary (stateless call)
            summary = self.adapter.generate(
                prompt, stream=False, max_tokens=max_tokens, temperature=0.3
            )

            self.logger.info(
                "flash_summarize_complete",
                summary_length=len(summary),
                estimated_tokens=self.adapter.count_tokens(summary),
            )

            return summary.strip()

        except Exception as e:
            self.logger.error("flash_summarize_failed", error=str(e))
            # Fallback: return truncated turns text
            return f"Summary failed. Recent context: {turns_text[:500]}"

    def resummarize(self, notepad_entries: List[str], max_tokens: int = None) -> str:
        """
        Resummarize the entire context notepad into a compact version.
        Prioritizes recent entries if token limit is reached.

        Args:
            notepad_entries: List of notepad entry texts (newest first)
            max_tokens: Maximum tokens for resummarization

        Returns:
            Compact resummarized context
        """
        max_tokens = max_tokens or self.config.max_tokens

        # Format notepad entries
        notepad_text = "\n\n---\n\n".join(
            [f"Entry {i+1}: {entry}" for i, entry in enumerate(notepad_entries)]
        )

        # Create prompt
        prompt = self.RESUMMARIZE_PROMPT.format(
            max_tokens=max_tokens, notepad_text=notepad_text
        )

        try:
            self.logger.info(
                "flash_resummarize_start",
                num_entries=len(notepad_entries),
                max_tokens=max_tokens,
            )

            # Generate resummarization (stateless call)
            compact_context = self.adapter.generate(
                prompt, stream=False, max_tokens=max_tokens, temperature=0.3
            )

            self.logger.info(
                "flash_resummarize_complete",
                compact_length=len(compact_context),
                estimated_tokens=self.adapter.count_tokens(compact_context),
            )

            return compact_context.strip()

        except Exception as e:
            self.logger.error("flash_resummarize_failed", error=str(e))
            # Fallback: return most recent entries
            recent = "\n\n".join(notepad_entries[:3])
            return f"Resummarization failed. Recent entries: {recent}"

    def health_check(self) -> bool:
        """Check if flash model is healthy"""
        return self.adapter.health_check()

