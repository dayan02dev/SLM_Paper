"""GPT-4 zero-shot baseline for medical NER and classification (Table 3 & 4).

Provides the large-language-model baseline against which medical SLMs are
compared.  Key results from the paper:

  Table 3 -- NER F1 scores (zero-shot):
    NCBI Disease: 0.599
    BC5CDR:       0.520

  Table 4 -- Cost per 100 queries: $2-10 for GPT-4

Medical SLMs (PubMedBERT, BioGPT) outperform GPT-4 zero-shot by 30-40%
while running locally at effectively zero marginal cost.
"""

from __future__ import annotations

import json
import time
from typing import Any

from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Optional OpenAI dependency
# ---------------------------------------------------------------------------
try:
    import openai

    _OPENAI_AVAILABLE = True
except ImportError:
    _OPENAI_AVAILABLE = False
    logger.info(
        "openai package not installed. GPT4ZeroShotNER will raise on usage. "
        "Install with: pip install openai"
    )


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

_NER_SYSTEM_PROMPT = (
    "You are a biomedical named-entity recognition system. "
    "Given clinical or biomedical text, extract all medical entities and "
    "return them as a JSON array.  Each element must be an object with keys: "
    '"entity_type" (one of: Disease, Drug, Symptom, Procedure, Chemical, Gene), '
    '"text" (the exact span from the input), '
    '"start" (character offset of the span start), '
    '"end" (character offset of the span end). '
    "Return ONLY the JSON array, no other text."
)

_NER_USER_TEMPLATE = "Extract all medical entities from the following text:\n\n{text}"

_CLASSIFICATION_SYSTEM_PROMPT = (
    "You are a medical text classifier. "
    "Given a clinical text and a set of candidate labels, choose the single "
    "most appropriate label.  Return ONLY the label string, nothing else."
)

_CLASSIFICATION_USER_TEMPLATE = (
    "Classify the following clinical text into one of these labels: {labels}\n\n"
    "Text: {text}\n\n"
    "Label:"
)


# ---------------------------------------------------------------------------
# Cost tracking
# ---------------------------------------------------------------------------

# Pricing per 1K tokens (approximate, as of GPT-4-turbo 2024-04)
_GPT4_INPUT_COST_PER_1K = 0.01   # $0.01 / 1K input tokens (gpt-4-turbo)
_GPT4_OUTPUT_COST_PER_1K = 0.03  # $0.03 / 1K output tokens (gpt-4-turbo)


class CostTracker:
    """Tracks cumulative OpenAI API cost for a session."""

    def __init__(
        self,
        input_cost_per_1k: float = _GPT4_INPUT_COST_PER_1K,
        output_cost_per_1k: float = _GPT4_OUTPUT_COST_PER_1K,
    ):
        self.input_cost_per_1k = input_cost_per_1k
        self.output_cost_per_1k = output_cost_per_1k
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_queries = 0

    def update(self, input_tokens: int, output_tokens: int) -> None:
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.total_queries += 1

    @property
    def total_cost(self) -> float:
        return (
            self.total_input_tokens / 1000 * self.input_cost_per_1k
            + self.total_output_tokens / 1000 * self.output_cost_per_1k
        )

    @property
    def cost_per_100_queries(self) -> float:
        """Estimated cost per 100 queries (Table 4 metric)."""
        if self.total_queries == 0:
            return 0.0
        return (self.total_cost / self.total_queries) * 100

    def summary(self) -> dict[str, Any]:
        return {
            "total_queries": self.total_queries,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_cost_usd": round(self.total_cost, 4),
            "cost_per_100_queries_usd": round(self.cost_per_100_queries, 4),
        }


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

class GPT4ZeroShotNER:
    """GPT-4 zero-shot NER baseline for comparison (Table 3).

    This provides the LLM baseline that medical SLMs outperform by 30-40%.

    Usage::

        model = GPT4ZeroShotNER(api_key="sk-...")
        entities = model.predict(["The patient was diagnosed with diabetes."])
        labels  = model.predict_classification(
            ["Chest pain with shortness of breath"],
            labels=["Emergency", "Urgent", "Routine"],
        )
        print(model.cost_tracker.summary())

    Parameters
    ----------
    api_key : str or None
        OpenAI API key.  If *None*, falls back to the ``OPENAI_API_KEY``
        environment variable (the default ``openai`` library behaviour).
    model : str
        OpenAI model identifier.  Defaults to ``"gpt-4-turbo"``.
    temperature : float
        Sampling temperature.  Use 0.0 for deterministic outputs.
    max_tokens : int
        Maximum number of tokens in the completion.
    max_retries : int
        Number of retries on rate-limit / transient errors.
    retry_delay : float
        Base delay (seconds) between retries (doubled on each retry).
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gpt-4-turbo",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        max_retries: int = 3,
        retry_delay: float = 1.0,
    ):
        if not _OPENAI_AVAILABLE:
            raise ImportError(
                "The openai package is required for GPT4ZeroShotNER. "
                "Install it with: pip install openai"
            )

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.cost_tracker = CostTracker()

        # Initialise the OpenAI client
        kwargs: dict[str, Any] = {}
        if api_key is not None:
            kwargs["api_key"] = api_key
        self.client = openai.OpenAI(**kwargs)

        logger.info(f"GPT4ZeroShotNER initialised (model={model})")

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _call_api(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Send a chat-completion request with retry / rate-limit handling.

        Returns the raw response text from the model.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        delay = self.retry_delay
        last_exc: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )

                # Track cost
                usage = response.usage
                if usage is not None:
                    self.cost_tracker.update(
                        input_tokens=usage.prompt_tokens,
                        output_tokens=usage.completion_tokens,
                    )

                return response.choices[0].message.content or ""

            except openai.RateLimitError as exc:
                last_exc = exc
                logger.warning(
                    f"Rate limited (attempt {attempt}/{self.max_retries}), "
                    f"retrying in {delay:.1f}s..."
                )
                time.sleep(delay)
                delay *= 2

            except openai.APIConnectionError as exc:
                last_exc = exc
                logger.warning(
                    f"Connection error (attempt {attempt}/{self.max_retries}): {exc}"
                )
                time.sleep(delay)
                delay *= 2

            except openai.APIStatusError as exc:
                # Non-retryable API error (auth, bad request, etc.)
                logger.error(f"OpenAI API error: {exc.status_code} - {exc.message}")
                raise

        raise RuntimeError(
            f"OpenAI API call failed after {self.max_retries} attempts: {last_exc}"
        )

    @staticmethod
    def _parse_json_entities(raw: str) -> list[dict[str, Any]]:
        """Best-effort parse of JSON entity array from model output."""
        raw = raw.strip()

        # Strip markdown code fences if present
        if raw.startswith("```"):
            lines = raw.split("\n")
            # Remove first and last fence lines
            lines = [l for l in lines if not l.strip().startswith("```")]
            raw = "\n".join(lines).strip()

        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return parsed
            return [parsed]
        except json.JSONDecodeError:
            logger.warning(f"Failed to parse GPT-4 NER output as JSON: {raw[:200]}")
            return []

    # -----------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------

    def predict(
        self,
        texts: list[str],
    ) -> list[list[dict[str, Any]]]:
        """Extract medical entities from a list of texts (zero-shot NER).

        Parameters
        ----------
        texts : list[str]
            Input clinical / biomedical texts.

        Returns
        -------
        list[list[dict]]
            For each input text, a list of entity dicts with keys:
            ``entity_type``, ``text``, ``start``, ``end``.
        """
        all_entities: list[list[dict[str, Any]]] = []

        for text in texts:
            user_prompt = _NER_USER_TEMPLATE.format(text=text)
            raw_response = self._call_api(_NER_SYSTEM_PROMPT, user_prompt)

            entities = self._parse_json_entities(raw_response)

            # Normalise keys to match MedicalNERModel.predict() output format
            normalised: list[dict[str, Any]] = []
            for ent in entities:
                normalised.append({
                    "entity": ent.get("entity_type", "Unknown"),
                    "word": ent.get("text", ""),
                    "start": ent.get("start", -1),
                    "end": ent.get("end", -1),
                    "score": 1.0,  # GPT-4 does not provide token-level confidence
                })
            all_entities.append(normalised)

        return all_entities

    def predict_classification(
        self,
        texts: list[str],
        labels: list[str],
    ) -> list[str]:
        """Classify each text into one of the provided labels (zero-shot).

        Parameters
        ----------
        texts : list[str]
            Input clinical texts.
        labels : list[str]
            Candidate label strings (e.g. ``["Emergency", "Urgent", "Routine"]``).

        Returns
        -------
        list[str]
            Predicted label for each input text.
        """
        predictions: list[str] = []
        labels_str = ", ".join(labels)

        for text in texts:
            user_prompt = _CLASSIFICATION_USER_TEMPLATE.format(
                labels=labels_str,
                text=text,
            )
            raw_response = self._call_api(
                _CLASSIFICATION_SYSTEM_PROMPT, user_prompt
            )

            predicted_label = raw_response.strip().strip('"').strip("'")

            # Validate against the provided labels (fuzzy match)
            matched = self._match_label(predicted_label, labels)
            predictions.append(matched)

        return predictions

    @staticmethod
    def _match_label(predicted: str, valid_labels: list[str]) -> str:
        """Match GPT-4 output to the closest valid label.

        Tries exact match first, then case-insensitive, then substring.
        Falls back to the raw prediction if nothing matches.
        """
        # Exact match
        if predicted in valid_labels:
            return predicted

        # Case-insensitive
        lower_map = {l.lower(): l for l in valid_labels}
        if predicted.lower() in lower_map:
            return lower_map[predicted.lower()]

        # Substring containment
        for label in valid_labels:
            if label.lower() in predicted.lower():
                return label

        logger.warning(
            f"GPT-4 returned label '{predicted}' which does not match "
            f"any of {valid_labels}; returning as-is."
        )
        return predicted

    def get_cost_summary(self) -> dict[str, Any]:
        """Return a cost summary dict (for Table 4 comparison)."""
        return self.cost_tracker.summary()
