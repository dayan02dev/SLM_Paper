"""Tests for model factory and configuration."""

import pytest
from unittest.mock import patch, MagicMock

from src.utils.config import (
    ModelConfig,
    TrainingConfig,
    PipelineConfig,
    load_config,
    config_to_dict,
)
from src.models.model_factory import create_model


class TestModelConfig:
    """Test model configuration."""

    def test_default_config(self):
        """Default config should have expected values."""
        config = ModelConfig()
        assert "PubMedBERT" in config.name
        assert config.num_labels == 9
        assert config.max_seq_length == 256
        assert config.dropout == 0.1

    def test_custom_config(self):
        """Should accept custom values."""
        config = ModelConfig(
            name="clinicalbert",
            num_labels=15,
            max_seq_length=512,
        )
        assert config.name == "clinicalbert"
        assert config.num_labels == 15


class TestTrainingConfig:
    """Test training configuration matches paper's Table 9."""

    def test_default_matches_paper(self):
        """Default training config should match paper recommendations."""
        config = TrainingConfig()
        assert config.learning_rate == 2e-5  # Table 9: Most Common
        assert config.batch_size == 16       # Table 9: Most Common
        assert config.epochs == 3            # Table 9: Most Common
        assert config.weight_decay == 0.01   # Table 9
        assert config.max_grad_norm == 1.0   # Table 9
        assert config.warmup_ratio == 0.1    # Table 9: 10% of total

    def test_adam_config(self):
        """Adam optimizer config should match paper."""
        config = TrainingConfig()
        assert config.optimizer == "adam"
        assert config.adam_betas == (0.9, 0.999)
        assert config.adam_epsilon == 1e-8


class TestPipelineConfig:
    """Test pipeline configuration."""

    def test_default_pipeline(self):
        """PipelineConfig should have all sub-configs."""
        config = PipelineConfig()
        assert isinstance(config.model, ModelConfig)
        assert isinstance(config.training, TrainingConfig)

    def test_config_to_dict(self):
        """Should serialize config to dictionary."""
        config = PipelineConfig()
        d = config_to_dict(config)
        assert "model" in d
        assert "training" in d
        assert d["training"]["learning_rate"] == 2e-5

    def test_load_config_none(self):
        """None path should return default config."""
        config = load_config(None)
        assert isinstance(config, PipelineConfig)

    def test_load_config_missing_file(self):
        """Missing file should raise error."""
        with pytest.raises(FileNotFoundError):
            load_config("/nonexistent/path.yaml")

    def test_load_config_yaml(self, tmp_path):
        """Should load from YAML file."""
        import yaml
        config_file = tmp_path / "config.yaml"
        config_data = {
            "model": {"name": "clinicalbert", "num_labels": 5},
            "training": {"learning_rate": 3e-5, "epochs": 5},
        }
        with open(config_file, "w") as f:
            yaml.dump(config_data, f)

        config = load_config(config_file)
        assert config.model.name == "clinicalbert"
        assert config.model.num_labels == 5
        assert config.training.learning_rate == 3e-5
        assert config.training.epochs == 5


class TestModelFactory:
    """Test model creation factory."""

    @patch("src.models.model_factory.MedicalNERModel")
    def test_create_ner_model(self, mock_ner):
        """Should create NER model for task_type='ner'."""
        config = ModelConfig(task_type="ner")
        create_model(config)
        mock_ner.assert_called_once()

    @patch("src.models.model_factory.MedicalNERModel")
    def test_create_clinical_ner_model(self, mock_ner):
        """Should create clinical NER model with extended labels."""
        config = ModelConfig(task_type="clinical_ner")
        create_model(config)
        mock_ner.assert_called_once()

    @patch("src.models.model_factory.MedicalClassifier")
    def test_create_classifier(self, mock_cls):
        """Should create classifier for task_type='classification'."""
        config = ModelConfig(task_type="classification", num_labels=3)
        create_model(config)
        mock_cls.assert_called_once()

    @patch("src.models.model_factory.MedicalClassifier")
    def test_create_icd10_classifier(self, mock_cls):
        """Should create multi-label classifier for ICD-10."""
        config = ModelConfig(task_type="icd10", num_labels=20)
        create_model(config)
        mock_cls.assert_called_once()
        # ICD-10 should be multi-label
        call_kwargs = mock_cls.call_args[1]
        assert call_kwargs["multi_label"] is True

    def test_unknown_task_type(self):
        """Should raise ValueError for unknown task type."""
        config = ModelConfig(task_type="unknown")
        with pytest.raises(ValueError, match="Unknown task type"):
            create_model(config)
