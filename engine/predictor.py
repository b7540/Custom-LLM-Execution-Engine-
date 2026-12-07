"""
Predictive Dispatcher:
Analyzes incoming prompts to predict which experts are needed before token generation begins.
Supports:
1. Fast Keyword/Pattern Classifier (Zero overhead, Sub-millisecond)
2. Semantic Category Mapping
3. Pre-warming list (Primary experts for Hot VRAM + Backup experts for Warm RAM)
"""

import re
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class PredictionResult:
    category: str
    primary_experts: List[int]  # To be pushed into Hot VRAM immediately
    backup_experts: List[int]   # To be staged into Warm RAM in case of fallback
    confidence: float


class IntentPredictor:
    """
    Lightweight rule-based and intent-based predictor for MoE expert routing.
    Maps categories to expert affinities based on domain specialization.
    """
    def __init__(self, expert_mapping: Dict[str, Tuple[List[int], List[int]]] = None):
        # Default mapping of categories to (primary_hot_experts, backup_warm_experts)
        self.expert_mapping = expert_mapping or {
            "code": ([2, 5], [10, 11]),
            "math": ([3, 4], [12, 13]),
            "hindi": ([1, 7], [14, 15]),
            "creative": ([6, 8], [0, 9]),
            "general": ([0, 9], [2, 3]),
        }

        # Keyword dictionaries for instant matching
        self.keyword_rules = {
            "code": [
                r"\b(code|python|function|def|bug|error|loop|class|script|sql|api|javascript|html|git|compile)\b",
                r"(\{|\}|=>|==|!=|def |return |import )"
            ],
            "math": [
                r"\b(math|calculate|equation|solve|integral|derivative|formula|prime|matrix|algebra|probability|sum)\b",
                r"(\+|\*|\/|\^|=|\b\d+\s*[\+\-\*\/]\s*\d+\b)"
            ],
            "hindi": [
                r"\b(hindi|kahani|kya|hai|kaise|batao|samjhao|namaste|shukriya|karo|likho|dost|zindagi)\b"
            ],
            "creative": [
                r"\b(story|poem|write|novel|imagine|character|fantasy|fiction|rhyme|creative|dialogue|scene)\b"
            ],
        }

    def predict(self, prompt: str) -> PredictionResult:
        """
        Analyzes the prompt text and returns predicted primary and backup experts.
        Takes < 0.1ms to execute, adding zero inference delay.
        """
        prompt_lower = prompt.lower()
        matched_scores = {}

        for category, patterns in self.keyword_rules.items():
            score = 0
            for pattern in patterns:
                matches = re.findall(pattern, prompt_lower)
                score += len(matches)
            if score > 0:
                matched_scores[category] = score

        if not matched_scores:
            chosen_category = "general"
            confidence = 0.5
        else:
            chosen_category = max(matched_scores, key=matched_scores.get)
            total_hits = sum(matched_scores.values())
            confidence = min(0.95, matched_scores[chosen_category] / total_hits)

        primary, backup = self.expert_mapping.get(
            chosen_category, self.expert_mapping["general"]
        )

        return PredictionResult(
            category=chosen_category,
            primary_experts=primary,
            backup_experts=backup,
            confidence=confidence
        )

    def register_custom_mapping(self, category: str, primary: List[int], backup: List[int]):
        """Allows dynamically adding or updating category-to-expert affinities."""
        self.expert_mapping[category] = (primary, backup)
