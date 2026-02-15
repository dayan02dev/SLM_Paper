"""Medical text classification model for ICD-10 coding and diagnosis.

Supports multi-label classification (ICD-10) and single-label classification
(disease detection, triage levels) using PubMedBERT/ClinicalBERT.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    AutoConfig,
)
from typing import Any

from src.utils.logger import get_logger

logger = get_logger(__name__)


class MedicalClassifier(nn.Module):
    """Sequence classification model for medical text.

    Handles both multi-label (ICD-10 coding) and single-label classification
    with class-weighted loss for imbalanced medical datasets.
    """

    SUPPORTED_MODELS = {
        "pubmedbert": "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
        "clinicalbert": "emilyalsentzer/Bio_ClinicalBERT",
        "biobert": "dmis-lab/biobert-base-cased-v1.2",
        "bert-base": "bert-base-uncased",
    }

    def __init__(
        self,
        model_name: str = "pubmedbert",
        num_labels: int = 2,
        label_names: list[str] | None = None,
        multi_label: bool = False,
        class_weights: list[float] | None = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_labels = num_labels
        self.multi_label = multi_label
        self.label_names = label_names or [str(i) for i in range(num_labels)]
        self.label2id = {name: i for i, name in enumerate(self.label_names)}
        self.id2label = {i: name for i, name in enumerate(self.label_names)}

        pretrained_name = self.SUPPORTED_MODELS.get(model_name, model_name)
        logger.info(
            f"Loading classifier: {pretrained_name}, "
            f"labels={num_labels}, multi_label={multi_label}"
        )

        problem_type = "multi_label_classification" if multi_label else "single_label_classification"
        config = AutoConfig.from_pretrained(
            pretrained_name,
            num_labels=num_labels,
            problem_type=problem_type,
            id2label=self.id2label,
            label2id=self.label2id,
            hidden_dropout_prob=dropout,
        )

        self.model = AutoModelForSequenceClassification.from_pretrained(
            pretrained_name,
            config=config,
            ignore_mismatched_sizes=True,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(pretrained_name)

        # Class weights for imbalanced datasets (common in medical data)
        if class_weights is not None:
            self.register_buffer(
                "class_weights", torch.tensor(class_weights, dtype=torch.float)
            )
        else:
            self.class_weights = None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            labels=labels,
        )

        result: dict[str, torch.Tensor] = {"logits": outputs.logits}

        if labels is not None:
            if self.class_weights is not None:
                # Recompute loss with class weights
                if self.multi_label:
                    loss_fn = nn.BCEWithLogitsLoss(
                        pos_weight=self.class_weights.to(labels.device)
                    )
                    result["loss"] = loss_fn(outputs.logits, labels.float())
                else:
                    loss_fn = nn.CrossEntropyLoss(
                        weight=self.class_weights.to(labels.device)
                    )
                    result["loss"] = loss_fn(outputs.logits, labels)
            else:
                result["loss"] = outputs.loss

        return result

    def predict(
        self,
        texts: list[str],
        batch_size: int = 16,
        threshold: float = 0.5,
        device: str = "cpu",
    ) -> list[dict[str, Any]]:
        """Predict labels for a list of texts.

        For multi-label: returns all labels above threshold.
        For single-label: returns top-1 predicted label.
        """
        self.model.eval()
        self.model.to(device)
        all_predictions = []

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i : i + batch_size]
            encodings = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)

            with torch.no_grad():
                outputs = self.forward(**encodings)
                logits = outputs["logits"]

            if self.multi_label:
                probs = torch.sigmoid(logits)
                for prob in probs:
                    labels_above = (prob >= threshold).nonzero(as_tuple=True)[0]
                    prediction = {
                        "labels": [self.id2label[idx.item()] for idx in labels_above],
                        "scores": [prob[idx].item() for idx in labels_above],
                    }
                    all_predictions.append(prediction)
            else:
                probs = torch.softmax(logits, dim=-1)
                top_scores, top_ids = torch.max(probs, dim=-1)
                for score, label_id in zip(top_scores, top_ids):
                    all_predictions.append({
                        "label": self.id2label[label_id.item()],
                        "score": score.item(),
                    })

        return all_predictions

    @staticmethod
    def compute_class_weights(
        labels: list[int] | torch.Tensor, num_classes: int
    ) -> list[float]:
        """Compute inverse-frequency class weights for imbalanced datasets.

        Critical for medical datasets where disease prevalence is typically
        skewed (e.g., 5% positive rate in screening).
        """
        if isinstance(labels, torch.Tensor):
            labels = labels.tolist()
        counts = [0] * num_classes
        for label in labels:
            if isinstance(label, list):
                for l in label:
                    counts[l] += 1
            else:
                counts[label] += 1
        total = sum(counts)
        weights = []
        for count in counts:
            if count == 0:
                weights.append(1.0)
            else:
                weights.append(total / (num_classes * count))
        return weights
