"""
Context Notepad

Append-only log of flash-generated summaries with trimming/eviction policy.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional
import structlog

logger = structlog.get_logger()


@dataclass
class NotepadEntry:
    """Single entry in the context notepad"""

    id: str
    timestamp: datetime
    turn_range: tuple[int, int]  # (start_turn, end_turn)
    summary_text: str
    approx_tokens: int
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization"""
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat(),
            "turn_range": self.turn_range,
            "summary_text": self.summary_text,
            "approx_tokens": self.approx_tokens,
            "metadata": self.metadata,
        }


class ContextNotepad:
    """
    Maintains append-only log of flash-generated context summaries.
    Supports trimming/eviction policy to stay within token limits.
    """

    def __init__(self, context_limit_tokens: int = 2048):
        """
        Initialize context notepad.

        Args:
            context_limit_tokens: Maximum total tokens to keep in notepad
        """
        self.context_limit_tokens = context_limit_tokens
        self.entries: List[NotepadEntry] = []
        self.logger = logger.bind(component="context_notepad")
        self.total_tokens = 0
        self.entry_counter = 0

    def append(
        self,
        summary_text: str,
        turn_range: tuple[int, int],
        approx_tokens: int,
        metadata: Optional[dict] = None,
    ) -> NotepadEntry:
        """
        Append a new summary entry to the notepad.

        Args:
            summary_text: Summary text content
            turn_range: Tuple of (start_turn, end_turn) this summary covers
            approx_tokens: Approximate token count for this summary
            metadata: Optional metadata dictionary

        Returns:
            Created NotepadEntry
        """
        self.entry_counter += 1
        entry = NotepadEntry(
            id=f"entry_{self.entry_counter}",
            timestamp=datetime.now(),
            turn_range=turn_range,
            summary_text=summary_text,
            approx_tokens=approx_tokens,
            metadata=metadata or {},
        )

        self.entries.append(entry)
        self.total_tokens += approx_tokens

        self.logger.info(
            "notepad_entry_added",
            entry_id=entry.id,
            turn_range=turn_range,
            tokens=approx_tokens,
            total_tokens=self.total_tokens,
        )

        # Check if we need to trim
        if self.total_tokens > self.context_limit_tokens:
            self._trim_old_entries()

        return entry

    def _trim_old_entries(self):
        """
        Trim oldest entries until total tokens is under limit.
        Keeps most recent entries (LIFO eviction).
        """
        self.logger.info(
            "notepad_trimming_start",
            total_tokens=self.total_tokens,
            limit=self.context_limit_tokens,
            num_entries=len(self.entries),
        )

        removed_count = 0
        while self.total_tokens > self.context_limit_tokens and len(self.entries) > 1:
            # Remove oldest entry (first in list)
            removed = self.entries.pop(0)
            self.total_tokens -= removed.approx_tokens
            removed_count += 1

            self.logger.debug(
                "notepad_entry_removed",
                entry_id=removed.id,
                tokens_removed=removed.approx_tokens,
            )

        self.logger.info(
            "notepad_trimming_complete",
            removed_count=removed_count,
            remaining_entries=len(self.entries),
            total_tokens=self.total_tokens,
        )

    def get_all_summaries(self, newest_first: bool = True) -> List[str]:
        """
        Get all summary texts from the notepad.

        Args:
            newest_first: If True, return with newest first; else oldest first

        Returns:
            List of summary text strings
        """
        entries = list(reversed(self.entries)) if newest_first else self.entries
        return [entry.summary_text for entry in entries]

    def get_compact_context(self, max_tokens: Optional[int] = None) -> str:
        """
        Get compact context string from most recent entries within token limit.

        Args:
            max_tokens: Maximum tokens to include (defaults to context_limit_tokens)

        Returns:
            Compact context string
        """
        max_tokens = max_tokens or self.context_limit_tokens
        included_entries = []
        token_count = 0

        # Start from newest and work backwards
        for entry in reversed(self.entries):
            if token_count + entry.approx_tokens > max_tokens:
                break
            included_entries.insert(0, entry)  # Maintain chronological order
            token_count += entry.approx_tokens

        if not included_entries:
            return ""

        # Format as compact context
        context_parts = [
            f"[{entry.timestamp.strftime('%H:%M:%S')}] {entry.summary_text}"
            for entry in included_entries
        ]

        return "\n\n".join(context_parts)

    def clear(self):
        """Clear all entries from the notepad"""
        num_entries = len(self.entries)
        self.entries.clear()
        self.total_tokens = 0
        self.logger.info("notepad_cleared", removed_entries=num_entries)

    def get_stats(self) -> dict:
        """Get notepad statistics"""
        return {
            "total_entries": len(self.entries),
            "total_tokens": self.total_tokens,
            "context_limit": self.context_limit_tokens,
            "utilization": (
                self.total_tokens / self.context_limit_tokens
                if self.context_limit_tokens > 0
                else 0
            ),
            "oldest_entry": (
                self.entries[0].timestamp.isoformat() if self.entries else None
            ),
            "newest_entry": (
                self.entries[-1].timestamp.isoformat() if self.entries else None
            ),
        }

    def __len__(self) -> int:
        """Return number of entries"""
        return len(self.entries)

    def __repr__(self) -> str:
        return (
            f"ContextNotepad(entries={len(self.entries)}, "
            f"tokens={self.total_tokens}/{self.context_limit_tokens})"
        )

