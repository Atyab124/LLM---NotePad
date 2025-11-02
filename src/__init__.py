"""
Hallucination Delay Framework

An open-source Python framework for detecting and mitigating LLM hallucinations
with automatic context refresh.
"""

__version__ = "0.1.0"
__author__ = "Hallucination Delay Contributors"

from src.adapters.llm_adapter import LLMProviderAdapter, ModelConfig
from src.components.chat_handler import ChatHandler
from src.components.flash_summarizer import FlashSummarizer
from src.components.hallucination_detector import HallucinationDetector
from src.components.notepad import ContextNotepad, NotepadEntry

__all__ = [
    "LLMProviderAdapter",
    "ModelConfig",
    "ChatHandler",
    "FlashSummarizer",
    "HallucinationDetector",
    "ContextNotepad",
    "NotepadEntry",
]

