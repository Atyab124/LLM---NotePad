"""
Hallucination Detector

Detects hallucinations using multiple robust techniques:
1. Entropy-based uncertainty estimation
2. Self-consistency / metamorphic checks
3. Optional internal representation probes (MHAD)
"""

from typing import List, Dict, Any, Tuple
from dataclasses import dataclass, field
import math
import structlog
from src.adapters.llm_adapter import LLMProviderAdapter, create_adapter, ModelConfig
from src.components.chat_handler import ConversationTurn

logger = structlog.get_logger()


@dataclass
class DetectionResult:
    """Result of hallucination detection"""

    is_hallucinating: bool
    confidence: float  # 0.0 to 1.0
    score: float  # Aggregate detection score
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> dict:
        """Convert to dictionary"""
        return {
            "is_hallucinating": self.is_hallucinating,
            "confidence": self.confidence,
            "score": self.score,
            "reason": self.reason,
            "diagnostics": self.diagnostics,
        }


class HallucinationDetector:
    """
    Detects hallucinations using configurable pipeline of detection methods.
    """

    def __init__(
        self,
        config: ModelConfig,
        interval_turns: int = 3,
        entropy_threshold: float = 2.5,
        consistency_threshold: float = 0.7,
        enable_entropy: bool = True,
        enable_consistency: bool = True,
        enable_internal_probes: bool = False,
        num_consistency_samples: int = 3,
        weights: Dict[str, float] = None,
    ):
        """
        Initialize hallucination detector.

        Args:
            config: Model configuration (can be same as main or separate verification model)
            interval_turns: Check every N turns
            entropy_threshold: Threshold for entropy detection (higher = more suspicious)
            consistency_threshold: Similarity threshold for self-consistency (lower = more suspicious)
            enable_entropy: Enable entropy-based detection
            enable_consistency: Enable metamorphic consistency checks
            enable_internal_probes: Enable internal representation probes (advanced)
            num_consistency_samples: Number of samples for consistency check
            weights: Detection method weights (defaults to equal weighting)
        """
        self.config = config
        self.interval_turns = interval_turns
        self.entropy_threshold = entropy_threshold
        self.consistency_threshold = consistency_threshold
        self.enable_entropy = enable_entropy
        self.enable_consistency = enable_consistency
        self.enable_internal_probes = enable_internal_probes
        self.num_consistency_samples = num_consistency_samples

        # Default weights
        self.weights = weights or {"entropy": 0.6, "consistency": 0.4}

        self.adapter: LLMProviderAdapter = create_adapter(config)
        self.logger = logger.bind(component="hallucination_detector")

        self.last_checked_turn = 0
        self.detection_count = 0
        self.alert_count = 0

    def should_check(self, current_turn: int) -> bool:
        """
        Check if we should run detection based on current turn.

        Args:
            current_turn: Current conversation turn number

        Returns:
            True if detection should run
        """
        turns_since_last = current_turn - self.last_checked_turn
        return turns_since_last >= self.interval_turns

    def check(
        self, recent_turns: List[ConversationTurn], current_turn: int
    ) -> DetectionResult:
        """
        Check recent turns for hallucination signals.

        Args:
            recent_turns: Recent conversation turns to check
            current_turn: Current turn number

        Returns:
            DetectionResult with hallucination verdict and diagnostics
        """
        self.detection_count += 1
        self.last_checked_turn = current_turn

        self.logger.info(
            "detector_check_start",
            current_turn=current_turn,
            num_turns=len(recent_turns),
        )

        # Extract assistant outputs
        assistant_outputs = [
            turn.content for turn in recent_turns if turn.role == "assistant"
        ]

        if not assistant_outputs:
            self.logger.debug("detector_no_assistant_outputs")
            return DetectionResult(
                is_hallucinating=False,
                confidence=0.0,
                score=0.0,
                reason="No assistant outputs to check",
            )

        # Run detection pipeline
        signals = {}
        diagnostics = {}

        # 1. Entropy-based detection
        if self.enable_entropy:
            entropy_signal, entropy_diag = self._check_entropy(
                assistant_outputs[-1], recent_turns
            )
            signals["entropy"] = entropy_signal
            diagnostics["entropy"] = entropy_diag

        # 2. Self-consistency / metamorphic checks
        if self.enable_consistency:
            consistency_signal, consistency_diag = self._check_consistency(
                recent_turns
            )
            signals["consistency"] = consistency_signal
            diagnostics["consistency"] = consistency_diag

        # 3. Internal representation probes (optional, advanced)
        if self.enable_internal_probes:
            # This would require access to model internals
            # For now, we skip this in the MVP
            self.logger.debug("detector_internal_probes_not_implemented")

        # Aggregate signals into final score
        score = self._aggregate_signals(signals)
        is_hallucinating = score > 0.5  # Threshold for binary decision
        confidence = abs(score - 0.5) * 2  # Confidence based on distance from threshold

        # Determine reason
        reason = self._generate_reason(signals, score)

        result = DetectionResult(
            is_hallucinating=is_hallucinating,
            confidence=confidence,
            score=score,
            diagnostics=diagnostics,
            reason=reason,
        )

        if is_hallucinating:
            self.alert_count += 1
            self.logger.warning(
                "detector_hallucination_detected",
                score=score,
                confidence=confidence,
                reason=reason,
            )
        else:
            self.logger.info("detector_check_passed", score=score)

        return result

    def _check_entropy(
        self, output: str, recent_turns: List[ConversationTurn]
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Check entropy/uncertainty in the output.

        Returns:
            Tuple of (signal_value, diagnostics)
            signal_value: 0.0 (no hallucination) to 1.0 (high hallucination risk)
        """
        try:
            # Try to get logprobs if available
            # Build a simple prompt from recent context
            context = self._build_context_prompt(recent_turns[:-1])
            prompt = f"{context}\n\nAssistant: {output}"

            text, logprobs = self.adapter.generate_with_logprobs(prompt, max_tokens=10)

            if logprobs:
                # Calculate average entropy from logprobs
                avg_entropy = self._calculate_entropy_from_logprobs(logprobs)

                # Normalize to 0-1 scale
                signal = min(avg_entropy / self.entropy_threshold, 1.0)

                diagnostics = {
                    "method": "logprobs",
                    "avg_entropy": avg_entropy,
                    "threshold": self.entropy_threshold,
                    "num_tokens": len(logprobs),
                }

                self.logger.debug(
                    "detector_entropy_check",
                    avg_entropy=avg_entropy,
                    signal=signal,
                )

                return signal, diagnostics
            else:
                # Fallback: use output length and repetition as proxy
                return self._entropy_fallback(output)

        except Exception as e:
            self.logger.warning("detector_entropy_failed", error=str(e))
            # Fallback on error
            return self._entropy_fallback(output)

    def _entropy_fallback(self, output: str) -> Tuple[float, Dict[str, Any]]:
        """
        Fallback entropy estimation when logprobs unavailable.
        Uses output characteristics as proxy.
        """
        # Check for repetition
        words = output.lower().split()
        if len(words) < 5:
            return 0.0, {"method": "fallback", "reason": "output_too_short"}

        # Calculate word diversity
        unique_ratio = len(set(words)) / len(words)

        # Lower diversity suggests repetition/hallucination
        signal = 1.0 - unique_ratio

        diagnostics = {
            "method": "fallback_diversity",
            "unique_ratio": unique_ratio,
            "total_words": len(words),
            "unique_words": len(set(words)),
        }

        return signal, diagnostics

    def _calculate_entropy_from_logprobs(
        self, logprobs: List[Dict[str, Any]]
    ) -> float:
        """
        Calculate average entropy from token log probabilities.

        Args:
            logprobs: List of token logprob dictionaries

        Returns:
            Average entropy across tokens
        """
        entropies = []

        for token_data in logprobs:
            if "top_logprobs" in token_data:
                # Calculate entropy from top logprobs
                probs = [
                    math.exp(lp["logprob"]) for lp in token_data["top_logprobs"]
                ]
                # Normalize
                total = sum(probs)
                if total > 0:
                    probs = [p / total for p in probs]

                # Calculate entropy: -sum(p * log(p))
                entropy = -sum(p * math.log(p + 1e-10) for p in probs if p > 0)
                entropies.append(entropy)

        return sum(entropies) / len(entropies) if entropies else 0.0

    def _check_consistency(
        self, recent_turns: List[ConversationTurn]
    ) -> Tuple[float, Dict[str, Any]]:
        """
        Check self-consistency using metamorphic mutations.

        Returns:
            Tuple of (signal_value, diagnostics)
            signal_value: 0.0 (consistent) to 1.0 (inconsistent/hallucinating)
        """
        try:
            if len(recent_turns) < 2:
                return 0.0, {"method": "consistency", "reason": "insufficient_turns"}

            # Get the last user query and assistant response
            last_assistant = None
            last_user = None

            for turn in reversed(recent_turns):
                if turn.role == "assistant" and last_assistant is None:
                    last_assistant = turn.content
                elif turn.role == "user" and last_user is None:
                    last_user = turn.content

                if last_assistant and last_user:
                    break

            if not last_user or not last_assistant:
                return 0.0, {"method": "consistency", "reason": "no_user_query"}

            # Generate mutations of the prompt
            mutations = self._generate_prompt_mutations(last_user)

            # Sample responses for each mutation
            responses = []
            for mutation in mutations[: self.num_consistency_samples]:
                try:
                    response = self.adapter.generate(
                        mutation, stream=False, max_tokens=100, temperature=0.7
                    )
                    responses.append(response)
                except Exception as e:
                    self.logger.debug("detector_consistency_sample_failed", error=str(e))

            if len(responses) < 2:
                return 0.0, {"method": "consistency", "reason": "insufficient_samples"}

            # Measure consistency across responses
            consistency_score = self._measure_consistency(responses)

            # Lower consistency = higher hallucination signal
            signal = 1.0 - consistency_score

            diagnostics = {
                "method": "consistency",
                "num_samples": len(responses),
                "consistency_score": consistency_score,
                "threshold": self.consistency_threshold,
            }

            self.logger.debug(
                "detector_consistency_check",
                consistency_score=consistency_score,
                signal=signal,
            )

            return signal, diagnostics

        except Exception as e:
            self.logger.warning("detector_consistency_failed", error=str(e))
            return 0.0, {"method": "consistency", "error": str(e)}

    def _generate_prompt_mutations(self, prompt: str) -> List[str]:
        """
        Generate metamorphic mutations of a prompt.

        Args:
            prompt: Original prompt

        Returns:
            List of mutated prompts
        """
        mutations = [
            prompt,  # Original
            f"Please answer: {prompt}",  # Polite prefix
            f"{prompt} (Please be specific)",  # Specificity request
            f"Question: {prompt}\nAnswer:",  # Q&A format
        ]

        return mutations

    def _measure_consistency(self, responses: List[str]) -> float:
        """
        Measure consistency across multiple responses.
        Uses simple word overlap as a proxy.

        Args:
            responses: List of response strings

        Returns:
            Consistency score 0.0 to 1.0 (higher = more consistent)
        """
        if len(responses) < 2:
            return 1.0

        # Convert to word sets
        word_sets = [set(resp.lower().split()) for resp in responses]

        # Calculate pairwise Jaccard similarity
        similarities = []
        for i in range(len(word_sets)):
            for j in range(i + 1, len(word_sets)):
                intersection = len(word_sets[i] & word_sets[j])
                union = len(word_sets[i] | word_sets[j])
                if union > 0:
                    similarity = intersection / union
                    similarities.append(similarity)

        return sum(similarities) / len(similarities) if similarities else 0.0

    def _build_context_prompt(self, turns: List[ConversationTurn]) -> str:
        """Build context prompt from turns"""
        parts = []
        for turn in turns:
            if turn.role == "user":
                parts.append(f"User: {turn.content}")
            elif turn.role == "assistant":
                parts.append(f"Assistant: {turn.content}")
        return "\n\n".join(parts)

    def _aggregate_signals(self, signals: Dict[str, float]) -> float:
        """
        Aggregate detection signals into final score.

        Args:
            signals: Dictionary of signal_name -> signal_value (0-1)

        Returns:
            Aggregated score 0.0 to 1.0
        """
        if not signals:
            return 0.0

        weighted_sum = 0.0
        total_weight = 0.0

        for signal_name, signal_value in signals.items():
            weight = self.weights.get(signal_name, 1.0)
            weighted_sum += signal_value * weight
            total_weight += weight

        return weighted_sum / total_weight if total_weight > 0 else 0.0

    def _generate_reason(self, signals: Dict[str, float], score: float) -> str:
        """Generate human-readable reason for detection result"""
        if score <= 0.3:
            return "Output appears consistent and confident"
        elif score <= 0.5:
            return "Minor uncertainty detected but within acceptable range"
        elif score <= 0.7:
            parts = []
            if signals.get("entropy", 0) > 0.5:
                parts.append("high uncertainty")
            if signals.get("consistency", 0) > 0.5:
                parts.append("inconsistent responses")
            return f"Moderate hallucination risk: {', '.join(parts) if parts else 'multiple signals'}"
        else:
            parts = []
            if signals.get("entropy", 0) > 0.7:
                parts.append("very high uncertainty")
            if signals.get("consistency", 0) > 0.7:
                parts.append("highly inconsistent")
            return f"High hallucination risk: {', '.join(parts) if parts else 'strong signals detected'}"

    def get_stats(self) -> dict:
        """Get detector statistics"""
        return {
            "detection_count": self.detection_count,
            "alert_count": self.alert_count,
            "alert_rate": (
                self.alert_count / self.detection_count
                if self.detection_count > 0
                else 0.0
            ),
            "last_checked_turn": self.last_checked_turn,
            "enabled_methods": {
                "entropy": self.enable_entropy,
                "consistency": self.enable_consistency,
                "internal_probes": self.enable_internal_probes,
            },
        }

    def __repr__(self) -> str:
        return (
            f"HallucinationDetector(interval={self.interval_turns}, "
            f"detections={self.detection_count}, alerts={self.alert_count})"
        )

