"""
Base LLM Provider Adapter Interface

Provides a unified interface for different LLM providers (Ollama, OpenAI, Anthropic, Bedrock).
"""

from typing import List, Dict, Any, Optional, Iterator
from abc import ABC, abstractmethod
from dataclasses import dataclass
import structlog

logger = structlog.get_logger()


@dataclass
class ModelConfig:
    """Configuration for LLM model"""

    provider: str  # ollama, openai, anthropic, bedrock
    model: str
    temperature: float = 0.7
    max_tokens: int = 500
    timeout: int = 60
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    additional_params: Dict[str, Any] = None

    def __post_init__(self):
        if self.additional_params is None:
            self.additional_params = {}


class LLMProviderAdapter(ABC):
    """
    Base adapter interface for LLM providers.
    All provider implementations must inherit from this class.
    """

    def __init__(self, config: ModelConfig):
        self.config = config
        self.logger = logger.bind(provider=config.provider, model=config.model)

    @abstractmethod
    def generate(
        self, prompt: str, stream: bool = False, **kwargs
    ) -> str | Iterator[str]:
        """
        Generate text from prompt.

        Args:
            prompt: Input prompt text
            stream: If True, return iterator of chunks; if False, return complete text
            **kwargs: Additional provider-specific parameters

        Returns:
            Complete text or iterator of text chunks
        """
        pass

    @abstractmethod
    def generate_with_logprobs(
        self, prompt: str, **kwargs
    ) -> tuple[str, List[Dict[str, Any]]]:
        """
        Generate text with log probabilities for each token.

        Args:
            prompt: Input prompt text
            **kwargs: Additional provider-specific parameters

        Returns:
            Tuple of (generated_text, list of token log probabilities)
        """
        pass

    @abstractmethod
    def health_check(self) -> bool:
        """
        Check if provider is reachable and healthy.

        Returns:
            True if provider is healthy, False otherwise
        """
        pass

    def count_tokens(self, text: str) -> int:
        """
        Estimate token count for text.
        Default implementation uses rough approximation.
        Subclasses should override with provider-specific tokenizer.

        Args:
            text: Text to count tokens for

        Returns:
            Estimated token count
        """
        # Rough approximation: ~4 chars per token
        return len(text) // 4


class OllamaAdapter(LLMProviderAdapter):
    """Adapter for Ollama local models"""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        import ollama

        self.client = ollama.Client(host=config.base_url or "http://localhost:11434")

    def generate(
        self, prompt: str, stream: bool = False, **kwargs
    ) -> str | Iterator[str]:
        """Generate text using Ollama"""
        try:
            params = {
                "model": self.config.model,
                "prompt": prompt,
                "stream": stream,
                "options": {
                    "temperature": kwargs.get("temperature", self.config.temperature),
                    "num_predict": kwargs.get("max_tokens", self.config.max_tokens),
                },
            }

            self.logger.debug("ollama_generate", params=params)

            if stream:

                def stream_generator():
                    for chunk in self.client.generate(**params):
                        if "response" in chunk:
                            yield chunk["response"]

                return stream_generator()
            else:
                response = self.client.generate(**params)
                return response["response"]

        except Exception as e:
            self.logger.error("ollama_generate_failed", error=str(e))
            raise

    def generate_with_logprobs(
        self, prompt: str, **kwargs
    ) -> tuple[str, List[Dict[str, Any]]]:
        """
        Generate with log probabilities.
        Note: Ollama doesn't natively support logprobs, so this is a fallback.
        """
        self.logger.warning(
            "ollama_logprobs_not_supported",
            message="Ollama doesn't provide logprobs, returning empty list",
        )
        text = self.generate(prompt, stream=False, **kwargs)
        return text, []

    def health_check(self) -> bool:
        """Check Ollama server health"""
        try:
            # Try to list models as a health check
            self.client.list()
            return True
        except Exception as e:
            self.logger.error("ollama_health_check_failed", error=str(e))
            return False


class OpenAIAdapter(LLMProviderAdapter):
    """Adapter for OpenAI API"""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        from openai import OpenAI

        self.client = OpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout,
        )

    def generate(
        self, prompt: str, stream: bool = False, **kwargs
    ) -> str | Iterator[str]:
        """Generate text using OpenAI"""
        try:
            messages = [{"role": "user", "content": prompt}]

            params = {
                "model": self.config.model,
                "messages": messages,
                "temperature": kwargs.get("temperature", self.config.temperature),
                "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
                "stream": stream,
            }

            self.logger.debug("openai_generate", params=params)

            if stream:

                def stream_generator():
                    response = self.client.chat.completions.create(**params)
                    for chunk in response:
                        if chunk.choices[0].delta.content:
                            yield chunk.choices[0].delta.content

                return stream_generator()
            else:
                response = self.client.chat.completions.create(**params)
                return response.choices[0].message.content

        except Exception as e:
            self.logger.error("openai_generate_failed", error=str(e))
            raise

    def generate_with_logprobs(
        self, prompt: str, **kwargs
    ) -> tuple[str, List[Dict[str, Any]]]:
        """Generate with log probabilities using OpenAI"""
        try:
            messages = [{"role": "user", "content": prompt}]

            params = {
                "model": self.config.model,
                "messages": messages,
                "temperature": kwargs.get("temperature", self.config.temperature),
                "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
                "logprobs": True,
                "top_logprobs": 5,
            }

            response = self.client.chat.completions.create(**params)
            text = response.choices[0].message.content

            # Extract logprobs
            logprobs = []
            if response.choices[0].logprobs:
                for token_data in response.choices[0].logprobs.content:
                    logprobs.append(
                        {
                            "token": token_data.token,
                            "logprob": token_data.logprob,
                            "top_logprobs": [
                                {"token": t.token, "logprob": t.logprob}
                                for t in token_data.top_logprobs
                            ],
                        }
                    )

            return text, logprobs

        except Exception as e:
            self.logger.error("openai_logprobs_failed", error=str(e))
            raise

    def health_check(self) -> bool:
        """Check OpenAI API health"""
        try:
            # Try to list models as a health check
            self.client.models.list()
            return True
        except Exception as e:
            self.logger.error("openai_health_check_failed", error=str(e))
            return False


class AnthropicAdapter(LLMProviderAdapter):
    """Adapter for Anthropic Claude API"""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        from anthropic import Anthropic

        self.client = Anthropic(api_key=config.api_key, timeout=config.timeout)

    def generate(
        self, prompt: str, stream: bool = False, **kwargs
    ) -> str | Iterator[str]:
        """Generate text using Anthropic"""
        try:
            params = {
                "model": self.config.model,
                "max_tokens": kwargs.get("max_tokens", self.config.max_tokens),
                "temperature": kwargs.get("temperature", self.config.temperature),
                "messages": [{"role": "user", "content": prompt}],
                "stream": stream,
            }

            self.logger.debug("anthropic_generate", params=params)

            if stream:

                def stream_generator():
                    with self.client.messages.stream(**params) as stream:
                        for text in stream.text_stream:
                            yield text

                return stream_generator()
            else:
                response = self.client.messages.create(**params)
                return response.content[0].text

        except Exception as e:
            self.logger.error("anthropic_generate_failed", error=str(e))
            raise

    def generate_with_logprobs(
        self, prompt: str, **kwargs
    ) -> tuple[str, List[Dict[str, Any]]]:
        """
        Generate with log probabilities.
        Note: Anthropic doesn't provide logprobs, so this is a fallback.
        """
        self.logger.warning(
            "anthropic_logprobs_not_supported",
            message="Anthropic doesn't provide logprobs, returning empty list",
        )
        text = self.generate(prompt, stream=False, **kwargs)
        return text, []

    def health_check(self) -> bool:
        """Check Anthropic API health"""
        try:
            # Simple test message to verify API key
            self.client.messages.create(
                model=self.config.model,
                max_tokens=10,
                messages=[{"role": "user", "content": "test"}],
            )
            return True
        except Exception as e:
            self.logger.error("anthropic_health_check_failed", error=str(e))
            return False


def create_adapter(config: ModelConfig) -> LLMProviderAdapter:
    """
    Factory function to create appropriate adapter based on provider.

    Args:
        config: Model configuration

    Returns:
        LLMProviderAdapter instance

    Raises:
        ValueError: If provider is not supported
    """
    adapters = {
        "ollama": OllamaAdapter,
        "openai": OpenAIAdapter,
        "anthropic": AnthropicAdapter,
    }

    adapter_class = adapters.get(config.provider.lower())
    if not adapter_class:
        raise ValueError(
            f"Unsupported provider: {config.provider}. "
            f"Supported providers: {list(adapters.keys())}"
        )

    return adapter_class(config)

