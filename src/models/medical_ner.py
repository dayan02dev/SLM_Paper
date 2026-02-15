"""Medical Named Entity Recognition model using PubMedBERT/ClinicalBERT/BioGPT.

Implements fine-tuning for clinical NER achieving F1 0.83-0.91 on tasks like
NCBI Disease, BC5CDR, and n2c2 as described in the paper.

BioGPT (347M params) is a causal language model that requires special handling:
  - NCBI Disease F1=0.868, BC5CDR F1=0.792 (Table 3)
  - Uses BioGptForTokenClassification when available, otherwise wraps the
    causal LM backbone with a custom token classification head.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    AutoConfig,
    AutoModel,
)
from typing import Any

from src.utils.logger import get_logger

logger = get_logger(__name__)


def _is_biogpt_model(model_name: str) -> bool:
    """Check whether the model identifier refers to BioGPT."""
    return "biogpt" in model_name.lower()

# Standard BIO NER label sets for medical entities
MEDICAL_NER_LABELS = [
    "O",
    "B-Disease",
    "I-Disease",
    "B-Drug",
    "I-Drug",
    "B-Symptom",
    "I-Symptom",
    "B-Procedure",
    "I-Procedure",
]

# Extended label set for clinical documents
CLINICAL_NER_LABELS = [
    "O",
    "B-Problem",
    "I-Problem",
    "B-Treatment",
    "I-Treatment",
    "B-Test",
    "I-Test",
    "B-Drug",
    "I-Drug",
    "B-Dosage",
    "I-Dosage",
    "B-Frequency",
    "I-Frequency",
    "B-Route",
    "I-Route",
    "B-Duration",
    "I-Duration",
]


class MedicalNERModel(nn.Module):
    """Token classification model for medical named entity recognition.

    Wraps HuggingFace transformer models (PubMedBERT, ClinicalBERT, BioBERT)
    with a token classification head for BIO-tagged NER.
    """

    # Supported pretrained model identifiers
    SUPPORTED_MODELS = {
        "pubmedbert": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
        "clinicalbert": "emilyalsentzer/Bio_ClinicalBERT",
        "biobert": "dmis-lab/biobert-base-cased-v1.2",
        "biogpt": "microsoft/biogpt",
        "bert-base": "bert-base-uncased",
    }

    def __init__(
        self,
        model_name: str = "pubmedbert",
        labels: list[str] | None = None,
        dropout: float = 0.1,
        use_crf: bool = False,
    ):
        super().__init__()
        self.labels = labels or MEDICAL_NER_LABELS
        self.label2id = {label: i for i, label in enumerate(self.labels)}
        self.id2label = {i: label for i, label in enumerate(self.labels)}
        self.num_labels = len(self.labels)
        self.use_crf = use_crf

        # Resolve model name
        pretrained_name = self.SUPPORTED_MODELS.get(model_name, model_name)
        self._is_biogpt = _is_biogpt_model(pretrained_name)
        logger.info(f"Loading NER model: {pretrained_name} with {self.num_labels} labels")

        if self._is_biogpt:
            self._init_biogpt(pretrained_name, dropout)
        else:
            self._init_encoder_model(pretrained_name, dropout)

        if use_crf:
            self.crf = CRFLayer(self.num_labels, labels=self.labels)

    # -----------------------------------------------------------------
    # Initialization helpers
    # -----------------------------------------------------------------

    def _init_encoder_model(self, pretrained_name: str, dropout: float) -> None:
        """Standard initialisation for encoder (BERT-family) models."""
        config = AutoConfig.from_pretrained(
            pretrained_name,
            num_labels=self.num_labels,
            id2label=self.id2label,
            label2id=self.label2id,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
        )

        self.model = AutoModelForTokenClassification.from_pretrained(
            pretrained_name,
            config=config,
            ignore_mismatched_sizes=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_name)

    def _init_biogpt(self, pretrained_name: str, dropout: float) -> None:
        """Initialise BioGPT for token-level NER.

        BioGPT is a causal (GPT-style) language model, not a masked LM.
        We first try the HuggingFace ``BioGptForTokenClassification`` class
        (available in transformers >= 4.29).  If it is not available we fall
        back to loading the raw ``BioGptModel`` backbone and attaching a
        lightweight token-classification head manually.
        """
        # Try the native token-classification variant first
        try:
            from transformers import BioGptForTokenClassification, BioGptConfig

            config = BioGptConfig.from_pretrained(
                pretrained_name,
                num_labels=self.num_labels,
                id2label=self.id2label,
                label2id=self.label2id,
                hidden_dropout_prob=dropout,
                attention_probs_dropout_prob=dropout,
            )
            self.model = BioGptForTokenClassification.from_pretrained(
                pretrained_name,
                config=config,
                ignore_mismatched_sizes=True,
            )
            logger.info("Loaded BioGPT via BioGptForTokenClassification")
        except (ImportError, Exception) as exc:
            logger.warning(
                f"BioGptForTokenClassification not available ({exc}); "
                "falling back to custom token-classification head on BioGptModel."
            )
            self._init_biogpt_custom_head(pretrained_name, dropout)

        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_name)

        # BioGPT tokenizer does not set a pad token by default
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            logger.info("Set BioGPT pad_token to eos_token")

    def _init_biogpt_custom_head(self, pretrained_name: str, dropout: float) -> None:
        """Build a custom token classification wrapper around BioGptModel.

        This is the fallback path when ``BioGptForTokenClassification`` is
        unavailable (older ``transformers`` versions).
        """
        try:
            from transformers import BioGptModel, BioGptConfig

            config = BioGptConfig.from_pretrained(pretrained_name)
            backbone = BioGptModel.from_pretrained(pretrained_name, config=config)
        except ImportError:
            # Last resort: use the generic AutoModel loader
            config = AutoConfig.from_pretrained(pretrained_name)
            backbone = AutoModel.from_pretrained(pretrained_name, config=config)

        hidden_size = config.hidden_size
        self.model = _BioGPTTokenClassificationWrapper(
            backbone=backbone,
            hidden_size=hidden_size,
            num_labels=self.num_labels,
            dropout=dropout,
        )
        logger.info(
            f"Built custom BioGPT token-classification head "
            f"(hidden_size={hidden_size}, num_labels={self.num_labels})"
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass through the model.

        Returns dict with 'loss' (if labels provided) and 'logits'.
        """
        # BioGPT (causal LM) does not use token_type_ids
        forward_kwargs: dict[str, Any] = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=None if self.use_crf else labels,
        )
        if not self._is_biogpt and token_type_ids is not None:
            forward_kwargs["token_type_ids"] = token_type_ids

        outputs = self.model(**forward_kwargs)

        result: dict[str, torch.Tensor] = {"logits": outputs.logits}

        if self.use_crf and labels is not None:
            result["loss"] = -self.crf(outputs.logits, labels, attention_mask)
        elif labels is not None:
            result["loss"] = outputs.loss

        return result

    def predict(
        self,
        texts: list[str],
        batch_size: int = 16,
        device: str = "cpu",
    ) -> list[list[dict[str, Any]]]:
        """Run NER prediction on a list of texts.

        Returns list of entity lists, each entity is a dict with
        'entity', 'word', 'start', 'end', 'score'.
        """
        self.model.eval()
        self.model.to(device)
        all_entities = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            encodings = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
                return_offsets_mapping=True,
            )

            offset_mapping = encodings.pop("offset_mapping")
            encodings = {k: v.to(device) for k, v in encodings.items()}

            with torch.no_grad():
                outputs = self.forward(**encodings)
                logits = outputs["logits"]

            if self.use_crf:
                predictions = self.crf.decode(logits, encodings["attention_mask"])
            else:
                predictions = torch.argmax(logits, dim=-1)

            probs = torch.softmax(logits, dim=-1)
            max_probs = torch.max(probs, dim=-1).values

            for j, (pred_ids, offsets, text) in enumerate(
                zip(predictions, offset_mapping, batch_texts)
            ):
                entities = self._extract_entities(
                    pred_ids, max_probs[j], offsets, text
                )
                all_entities.append(entities)

        return all_entities

    def _extract_entities(
        self,
        pred_ids: torch.Tensor,
        scores: torch.Tensor,
        offsets: torch.Tensor,
        text: str,
    ) -> list[dict[str, Any]]:
        """Extract entity spans from BIO predictions."""
        entities = []
        current_entity = None

        for idx, (pred_id, score, offset) in enumerate(zip(pred_ids, scores, offsets)):
            if offset[0] == 0 and offset[1] == 0:
                # Special token
                if current_entity is not None:
                    entities.append(current_entity)
                    current_entity = None
                continue

            label = self.id2label[pred_id.item()]
            start, end = offset[0].item(), offset[1].item()

            if label.startswith("B-"):
                if current_entity is not None:
                    entities.append(current_entity)
                current_entity = {
                    "entity": label[2:],
                    "word": text[start:end],
                    "start": start,
                    "end": end,
                    "score": score.item(),
                }
            elif label.startswith("I-") and current_entity is not None:
                if label[2:] == current_entity["entity"]:
                    current_entity["word"] = text[current_entity["start"] : end]
                    current_entity["end"] = end
                    current_entity["score"] = min(current_entity["score"], score.item())
                else:
                    entities.append(current_entity)
                    current_entity = None
            else:
                if current_entity is not None:
                    entities.append(current_entity)
                    current_entity = None

        if current_entity is not None:
            entities.append(current_entity)

        return entities

    def tokenize_and_align_labels(
        self,
        tokens: list[list[str]],
        labels: list[list[str]],
        max_length: int = 256,
    ) -> dict[str, torch.Tensor]:
        """Tokenize pre-tokenized inputs and align BIO labels with subword tokens.

        Uses the standard approach: assign label to first subword token,
        -100 to subsequent subwords (ignored in loss).
        """
        tokenized = self.tokenizer(
            tokens,
            is_split_into_words=True,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        aligned_labels = []
        for i, label_seq in enumerate(labels):
            word_ids = tokenized.word_ids(batch_index=i)
            previous_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != previous_word_idx:
                    label_ids.append(self.label2id.get(label_seq[word_idx], 0))
                else:
                    # Subsequent subword → copy I- tag or use -100
                    orig_label = label_seq[word_idx]
                    if orig_label.startswith("B-"):
                        label_ids.append(self.label2id.get("I-" + orig_label[2:], -100))
                    else:
                        label_ids.append(self.label2id.get(orig_label, -100))
                previous_word_idx = word_idx
            aligned_labels.append(label_ids)

        tokenized["labels"] = torch.tensor(aligned_labels)
        return tokenized


class _BioGPTTokenClassificationWrapper(nn.Module):
    """Lightweight wrapper that turns a BioGptModel backbone into a
    token-classification model compatible with the HuggingFace output API.

    This is used as a fallback when ``BioGptForTokenClassification`` is not
    available in the installed ``transformers`` version.
    """

    def __init__(
        self,
        backbone: nn.Module,
        hidden_size: int,
        num_labels: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        self.num_labels = num_labels
        self.loss_fn = nn.CrossEntropyLoss()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        **kwargs,
    ):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        hidden_states = outputs.last_hidden_state  # (batch, seq_len, hidden)
        hidden_states = self.dropout(hidden_states)
        logits = self.classifier(hidden_states)  # (batch, seq_len, num_labels)

        loss = None
        if labels is not None:
            # Flatten (batch*seq_len, num_labels) vs (batch*seq_len,)
            loss = self.loss_fn(
                logits.view(-1, self.num_labels),
                labels.view(-1),
            )

        return _TokenClassifierOutput(loss=loss, logits=logits)


class _TokenClassifierOutput:
    """Minimal output container that mirrors HuggingFace's
    ``TokenClassifierOutput`` so callers can use ``.logits`` / ``.loss``."""

    def __init__(self, loss: torch.Tensor | None, logits: torch.Tensor):
        self.loss = loss
        self.logits = logits


class CRFLayer(nn.Module):
    """Conditional Random Field layer for sequence labeling.

    Enforces valid BIO transition constraints for medical NER.
    """

    def __init__(self, num_tags: int, labels: list[str] | None = None):
        super().__init__()
        self.num_tags = num_tags
        self.labels = labels
        self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))
        self.start_transitions = nn.Parameter(torch.randn(num_tags))
        self.end_transitions = nn.Parameter(torch.randn(num_tags))

        self._init_constraints()

    def _init_constraints(self):
        """Initialize BIO transition constraints with large negative scores
        for invalid transitions (e.g., O -> I-Disease)."""
        if self.labels is None:
            return  # Soft constraints learned during training when labels unknown

        IMPOSSIBLE = -10000.0
        with torch.no_grad():
            for i, from_label in enumerate(self.labels):
                for j, to_label in enumerate(self.labels):
                    if to_label.startswith("I-"):
                        to_entity = to_label[2:]
                        # I-X can only follow B-X or I-X (same entity type)
                        if from_label == "O":
                            self.transitions[i, j] = IMPOSSIBLE
                        elif from_label.startswith("B-") and from_label[2:] != to_entity:
                            self.transitions[i, j] = IMPOSSIBLE
                        elif from_label.startswith("I-") and from_label[2:] != to_entity:
                            self.transitions[i, j] = IMPOSSIBLE
            # Cannot start a sequence with I- tags
            for i, label in enumerate(self.labels):
                if label.startswith("I-"):
                    self.start_transitions[i] = IMPOSSIBLE

    def forward(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute log-likelihood of the tag sequence."""
        seq_length = emissions.size(1)
        mask = mask.float()

        score = self.start_transitions[tags[:, 0]]
        score += emissions[:, 0].gather(1, tags[:, 0].unsqueeze(1)).squeeze(1)

        for i in range(1, seq_length):
            score += self.transitions[tags[:, i - 1], tags[:, i]] * mask[:, i]
            score += emissions[:, i].gather(1, tags[:, i].unsqueeze(1)).squeeze(1) * mask[:, i]

        last_tag_idx = mask.long().sum(dim=1) - 1
        last_tags = tags.gather(1, last_tag_idx.unsqueeze(1)).squeeze(1)
        score += self.end_transitions[last_tags]

        # Compute log partition (forward algorithm)
        log_partition = self._compute_log_partition(emissions, mask)

        return (score - log_partition).mean()

    def _compute_log_partition(
        self, emissions: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Forward algorithm for computing log partition function."""
        seq_length = emissions.size(1)

        score = self.start_transitions + emissions[:, 0]

        for i in range(1, seq_length):
            broadcast_score = score.unsqueeze(2)
            broadcast_emissions = emissions[:, i].unsqueeze(1)
            next_score = broadcast_score + self.transitions + broadcast_emissions
            next_score = torch.logsumexp(next_score, dim=1)
            score = torch.where(mask[:, i].unsqueeze(1).bool(), next_score, score)

        score += self.end_transitions
        return torch.logsumexp(score, dim=1)

    def decode(
        self, emissions: torch.Tensor, mask: torch.Tensor
    ) -> list[list[int]]:
        """Viterbi decoding for best tag sequences."""
        seq_length = emissions.size(1)
        mask = mask.bool()

        score = self.start_transitions + emissions[:, 0]
        history = []

        for i in range(1, seq_length):
            broadcast_score = score.unsqueeze(2)
            broadcast_emissions = emissions[:, i].unsqueeze(1)
            next_score = broadcast_score + self.transitions + broadcast_emissions
            next_score, indices = next_score.max(dim=1)
            score = torch.where(mask[:, i].unsqueeze(1), next_score, score)
            history.append(indices)

        score += self.end_transitions

        best_tags_list = []
        batch_size = emissions.size(0)

        for b in range(batch_size):
            seq_end = mask[b].long().sum() - 1
            best_last_tag = score[b].argmax().item()
            best_tags = [best_last_tag]

            for hist in reversed(history[:seq_end]):
                best_last_tag = hist[b][best_last_tag].item()
                best_tags.append(best_last_tag)

            best_tags.reverse()
            best_tags_list.append(best_tags)

        return best_tags_list
