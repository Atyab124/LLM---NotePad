"""
Configuration Loader

Loads and validates configuration from YAML files with environment variable support.
"""

import os
import yaml
from typing import Optional, Dict, Any
from pathlib import Path
import structlog
from pydantic import BaseModel, Field, field_validator
from dotenv import load_dotenv

from src.adapters.llm_adapter import ModelConfig
from src.orchestrator import OrchestratorConfig

logger = structlog.get_logger()

# Load environment variables
load_dotenv()


class FlashConfig(BaseModel):
    """Flash summarizer configuration"""

    interval_turns: int = Field(default=5, ge=1)
    resummary_interval: int = Field(default=3, ge=1)
    model: str = "llama2"
    provider: str = "ollama"
    context_limit_tokens: int = Field(default=2048, ge=256)
    max_summary_tokens: int = Field(default=300, ge=50)


class DetectorConfig(BaseModel):
    """Hallucination detector configuration"""

    interval_turns: int = Field(default=3, ge=1)
    entropy_threshold: float = Field(default=2.5, ge=0.0)
    consistency_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    enable_entropy: bool = True
    enable_consistency: bool = True
    enable_internal_probes: bool = False
    num_consistency_samples: int = Field(default=3, ge=1, le=10)
    weights: Dict[str, float] = Field(default_factory=lambda: {"entropy": 0.6, "consistency": 0.4})


class MainLLMConfig(BaseModel):
    """Main LLM configuration"""

    model: str = "llama2"
    provider: str = "ollama"
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=500, ge=10)
    restarts_allowed: int = Field(default=10, ge=0)
    system_prompt: str = "You are a helpful assistant. Provide accurate, factual responses."


class ProviderSettings(BaseModel):
    """Provider-specific settings"""

    base_url: Optional[str] = None
    timeout: int = Field(default=60, ge=1)
    api_key_env: Optional[str] = None


class ProvidersConfig(BaseModel):
    """All provider configurations"""

    ollama: ProviderSettings = Field(default_factory=lambda: ProviderSettings(
        base_url="http://localhost:11434", timeout=60
    ))
    openai: ProviderSettings = Field(default_factory=lambda: ProviderSettings(
        api_key_env="OPENAI_API_KEY", timeout=60
    ))
    anthropic: ProviderSettings = Field(default_factory=lambda: ProviderSettings(
        api_key_env="ANTHROPIC_API_KEY", timeout=60
    ))


class LoggingConfig(BaseModel):
    """Logging configuration"""

    level: str = "INFO"
    destination: str = "stdout"
    file_path: str = "logs/hallucination_delay.log"
    format: str = "json"
    include_timestamps: bool = True
    include_diagnostics: bool = True

    @field_validator('level')
    @classmethod
    def validate_level(cls, v: str) -> str:
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
        if v.upper() not in valid_levels:
            raise ValueError(f"Invalid log level. Must be one of: {valid_levels}")
        return v.upper()


class HallucinationDelayConfig(BaseModel):
    """Root configuration model"""

    flash: FlashConfig = Field(default_factory=FlashConfig)
    detector: DetectorConfig = Field(default_factory=DetectorConfig)
    main: MainLLMConfig = Field(default_factory=MainLLMConfig)
    providers: ProvidersConfig = Field(default_factory=ProvidersConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def load_config(config_path: Optional[str] = None) -> HallucinationDelayConfig:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to YAML config file (defaults to src/config/default.yaml)

    Returns:
        Validated configuration object
    """
    if config_path is None:
        # Use default config
        config_path = Path(__file__).parent / "config" / "default.yaml"

    config_path = Path(config_path)

    logger.info("config_load_start", path=str(config_path))

    if not config_path.exists():
        logger.warning(
            "config_file_not_found",
            path=str(config_path),
            using_defaults=True,
        )
        return HallucinationDelayConfig()

    try:
        with open(config_path, "r") as f:
            yaml_data = yaml.safe_load(f)

        config = HallucinationDelayConfig(**yaml_data)

        logger.info("config_loaded_successfully", path=str(config_path))
        return config

    except Exception as e:
        logger.error("config_load_failed", path=str(config_path), error=str(e))
        logger.warning("config_using_defaults")
        return HallucinationDelayConfig()


def create_orchestrator_config(config: HallucinationDelayConfig) -> OrchestratorConfig:
    """
    Create orchestrator configuration from loaded config.

    Args:
        config: Loaded configuration

    Returns:
        OrchestratorConfig ready for orchestrator initialization
    """
    # Get provider settings
    main_provider = config.providers.model_dump().get(config.main.provider, {})
    flash_provider = config.providers.model_dump().get(config.flash.provider, {})

    # Get API keys from environment if specified
    main_api_key = None
    if main_provider.get("api_key_env"):
        main_api_key = os.getenv(main_provider["api_key_env"])

    flash_api_key = None
    if flash_provider.get("api_key_env"):
        flash_api_key = os.getenv(flash_provider["api_key_env"])

    # Create model configs
    main_config = ModelConfig(
        provider=config.main.provider,
        model=config.main.model,
        temperature=config.main.temperature,
        max_tokens=config.main.max_tokens,
        timeout=main_provider.get("timeout", 60),
        api_key=main_api_key,
        base_url=main_provider.get("base_url"),
    )

    flash_config = ModelConfig(
        provider=config.flash.provider,
        model=config.flash.model,
        temperature=0.3,  # Lower temperature for summarization
        max_tokens=config.flash.max_summary_tokens,
        timeout=flash_provider.get("timeout", 60),
        api_key=flash_api_key,
        base_url=flash_provider.get("base_url"),
    )

    # Detector uses same provider as flash (small/fast model)
    detector_config = ModelConfig(
        provider=config.flash.provider,
        model=config.flash.model,
        temperature=0.7,
        max_tokens=100,
        timeout=flash_provider.get("timeout", 60),
        api_key=flash_api_key,
        base_url=flash_provider.get("base_url"),
    )

    # Create orchestrator config
    orch_config = OrchestratorConfig(
        main_config=main_config,
        flash_config=flash_config,
        detector_config=detector_config,
        system_prompt=config.main.system_prompt,
        flash_interval_turns=config.flash.interval_turns,
        flash_resummary_interval=config.flash.resummary_interval,
        flash_max_summary_tokens=config.flash.max_summary_tokens,
        flash_context_limit=config.flash.context_limit_tokens,
        detector_interval_turns=config.detector.interval_turns,
        detector_entropy_threshold=config.detector.entropy_threshold,
        detector_consistency_threshold=config.detector.consistency_threshold,
        detector_enable_entropy=config.detector.enable_entropy,
        detector_enable_consistency=config.detector.enable_consistency,
        detector_weights=config.detector.weights,
        max_restarts_allowed=config.main.restarts_allowed,
    )

    logger.info("orchestrator_config_created")
    return orch_config


def setup_logging(config: LoggingConfig):
    """
    Configure structured logging based on configuration.

    Args:
        config: Logging configuration
    """
    import logging

    # Set log level
    log_level = getattr(logging, config.level)
    logging.basicConfig(level=log_level)

    # Configure structlog
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso") if config.include_timestamps else lambda *args: {},
            structlog.processors.JSONRenderer() if config.format == "json" else structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )

    logger.info("logging_configured", level=config.level, format=config.format)

