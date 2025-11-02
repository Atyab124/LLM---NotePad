"""
Chat Handler - Main LLM Wrapper

Manages the primary conversation with users, maintains turn history,
and handles streaming responses.
"""

from typing import List, Dict, Any, Iterator, Optional
from dataclasses import dataclass, field
from datetime import datetime
import structlog
from src.adapters.llm_adapter import LLMProviderAdapter, create_adapter, ModelConfig

logger = structlog.get_logger()


@dataclass
class ConversationTurn:
    """Single turn in the conversation"""

    role: str  # 'user' or 'assistant' or 'system'
    content: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary"""
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp.isoformat(),
            "metadata": self.metadata,
        }


class ChatHandler:
    """
    Main LLM conversation handler.
    Maintains conversation state and generates responses.
    """

    def __init__(
        self,
        config: ModelConfig,
        system_prompt: str = "You are a helpful assistant. Provide accurate, factual responses.",
        initial_context: Optional[str] = None,
    ):
        """
        Initialize chat handler.

        Args:
            config: Model configuration
            system_prompt: System prompt for the LLM
            initial_context: Optional initial context to prepend
        """
        self.config = config
        self.system_prompt = system_prompt
        self.initial_context = initial_context
        self.adapter: LLMProviderAdapter = create_adapter(config)
        self.logger = logger.bind(component="chat_handler", model=config.model)

        # Conversation history
        self.turns: List[ConversationTurn] = []
        self.turn_counter = 0

        # Initialize with system prompt
        self._initialize_conversation()

        # Verify model is healthy
        if not self.adapter.health_check():
            self.logger.warning(
                "chat_model_health_check_failed",
                message="Chat model may not be available",
            )

    def _initialize_conversation(self):
        """Initialize conversation with system prompt and optional context"""
        system_content = self.system_prompt

        if self.initial_context:
            system_content += f"\n\nContext:\n{self.initial_context}"

        self.turns.append(
            ConversationTurn(
                role="system", content=system_content, metadata={"type": "system_init"}
            )
        )
        self.logger.info("chat_initialized", has_context=bool(self.initial_context))

    def generate(
        self, user_message: str, stream: bool = False, **kwargs
    ) -> str | Iterator[str]:
        """
        Generate response to user message.

        Args:
            user_message: User's input message
            stream: If True, stream the response; if False, return complete response
            **kwargs: Additional generation parameters

        Returns:
            Complete response or iterator of response chunks
        """
        self.turn_counter += 1

        # Add user message to conversation
        user_turn = ConversationTurn(
            role="user", content=user_message, metadata={"turn": self.turn_counter}
        )
        self.turns.append(user_turn)

        self.logger.info(
            "chat_generate_start",
            turn=self.turn_counter,
            message_length=len(user_message),
            stream=stream,
        )

        try:
            # Build prompt from conversation history
            prompt = self._build_prompt()

            # Generate response
            if stream:
                # Return streaming generator
                def stream_with_logging():
                    accumulated = []
                    for chunk in self.adapter.generate(prompt, stream=True, **kwargs):
                        accumulated.append(chunk)
                        yield chunk

                    # After streaming completes, log the full response
                    full_response = "".join(accumulated)
                    self._add_assistant_response(full_response)

                return stream_with_logging()
            else:
                # Generate complete response
                response = self.adapter.generate(prompt, stream=False, **kwargs)
                self._add_assistant_response(response)
                return response

        except Exception as e:
            self.logger.error("chat_generate_failed", turn=self.turn_counter, error=str(e))
            error_msg = f"Error generating response: {str(e)}"
            self._add_assistant_response(error_msg, metadata={"error": True})
            return error_msg

    def _build_prompt(self) -> str:
        """
        Build prompt from conversation history.
        Format depends on the provider, but we use a simple format here.
        """
        # For simplicity, we concatenate all turns
        # In production, you might want provider-specific formatting
        prompt_parts = []

        for turn in self.turns:
            if turn.role == "system":
                prompt_parts.append(f"System: {turn.content}")
            elif turn.role == "user":
                prompt_parts.append(f"User: {turn.content}")
            elif turn.role == "assistant":
                prompt_parts.append(f"Assistant: {turn.content}")

        prompt_parts.append("Assistant:")  # Prompt for next assistant response

        return "\n\n".join(prompt_parts)

    def _add_assistant_response(self, content: str, metadata: Optional[dict] = None):
        """Add assistant response to conversation history"""
        assistant_turn = ConversationTurn(
            role="assistant",
            content=content,
            metadata=metadata or {"turn": self.turn_counter},
        )
        self.turns.append(assistant_turn)

        self.logger.info(
            "chat_response_added",
            turn=self.turn_counter,
            response_length=len(content),
            has_error=metadata.get("error", False) if metadata else False,
        )

    def get_recent_turns(self, n: int = 5) -> List[ConversationTurn]:
        """
        Get the N most recent conversation turns (excluding system).

        Args:
            n: Number of recent turns to retrieve

        Returns:
            List of recent ConversationTurn objects
        """
        non_system_turns = [turn for turn in self.turns if turn.role != "system"]
        return non_system_turns[-n:]

    def get_conversation_history(self) -> List[Dict[str, Any]]:
        """Get full conversation history as list of dicts"""
        return [turn.to_dict() for turn in self.turns]

    def restart_with_context(self, compact_context: str):
        """
        Restart the conversation with a new compact context.
        Preserves system prompt but clears conversation history.

        Args:
            compact_context: Compact factual context to initialize with
        """
        self.logger.info(
            "chat_restart_initiated", context_length=len(compact_context)
        )

        # Clear existing turns
        old_turn_count = len(self.turns)
        self.turns.clear()
        self.turn_counter = 0

        # Reinitialize with new context
        self.initial_context = compact_context
        self._initialize_conversation()

        self.logger.info(
            "chat_restart_complete",
            old_turns=old_turn_count,
            new_context_set=True,
        )

    def get_stats(self) -> dict:
        """Get chat statistics"""
        user_turns = [t for t in self.turns if t.role == "user"]
        assistant_turns = [t for t in self.turns if t.role == "assistant"]

        return {
            "total_turns": len(self.turns),
            "user_turns": len(user_turns),
            "assistant_turns": len(assistant_turns),
            "current_turn": self.turn_counter,
            "total_tokens_estimate": sum(
                len(t.content) // 4 for t in self.turns
            ),  # Rough estimate
        }

    def __repr__(self) -> str:
        return f"ChatHandler(model={self.config.model}, turns={len(self.turns)})"

