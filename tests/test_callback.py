"""Unit tests for GrowtTrainerCallback."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from growt_huggingface.callback import GrowtTrainerCallback
from growt_huggingface.extractor import extract_features, _resolve_layer


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

class SimpleModel(nn.Module):
    """Minimal model for testing feature extraction."""

    def __init__(self, in_features: int = 10, hidden: int = 32, out_features: int = 5):
        super().__init__()
        self.encoder = nn.Linear(in_features, hidden)
        self.classifier = nn.Linear(hidden, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        return self.classifier(h)


class ViTLikeModel(nn.Module):
    """Simulates a ViTForImageClassification-style model."""

    def __init__(self):
        super().__init__()
        self.vit = nn.Module()
        self.vit.encoder = nn.Linear(10, 32)
        self.classifier = nn.Linear(32, 5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.vit.encoder(x)
        return self.classifier(h)


@pytest.fixture
def simple_model():
    return SimpleModel()


@pytest.fixture
def vit_model():
    return ViTLikeModel()


@pytest.fixture
def dataloader():
    x = torch.randn(50, 10)
    y = torch.randint(0, 5, (50,))
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=16)


@pytest.fixture
def mock_audit_result():
    return {
        "safe_to_deploy": True,
        "diagnosis": "SAFE",
        "ensemble_oracle": 0.92,
        "coverage": {"coverage_pct": 0.85},
        "consensus": {"pct_high": "92%", "flagged_indices": []},
        "classes_at_risk": [],
        "top_recommendations": ["Model looks good"],
        "report": "All clear",
    }


@pytest.fixture
def mock_metrics_result():
    return {
        "cosine": {"mean": 0.98, "std": 0.01},
        "sqnr": {"sqnr_db": 22.5, "noise_ratio": 0.005},
        "rank_preservation": {"rank_correlation_mean": 0.95, "perfect_rank_pct": 0.88},
        "summary": "Good quality",
    }


# ---------------------------------------------------------------------------
# Feature extraction tests
# ---------------------------------------------------------------------------

class TestExtractFeatures:

    def test_basic_extraction(self, simple_model, dataloader):
        feats, labels = extract_features(simple_model, dataloader, layer_name="encoder")
        assert isinstance(feats, np.ndarray)
        assert isinstance(labels, np.ndarray)
        assert feats.shape[0] == 50
        assert feats.shape[1] == 32  # hidden dim
        assert labels.shape[0] == 50

    def test_max_samples(self, simple_model, dataloader):
        feats, labels = extract_features(simple_model, dataloader, layer_name="encoder", max_samples=20)
        assert feats.shape[0] == 20
        assert labels.shape[0] == 20

    def test_auto_detect_layer(self, simple_model, dataloader):
        """Auto-detection should find the encoder (penultimate layer)."""
        feats, labels = extract_features(simple_model, dataloader)
        assert feats.shape[0] == 50
        assert feats.shape[1] == 32

    def test_vit_encoder_detection(self, vit_model):
        """Should find vit.encoder for ViT-style models."""
        layer = _resolve_layer(vit_model, None)
        assert layer is vit_model.vit.encoder

    def test_explicit_layer_name(self, simple_model):
        layer = _resolve_layer(simple_model, "encoder")
        assert layer is simple_model.encoder

    def test_dict_batch_format(self):
        """Test extraction with dict-style batches (HF format)."""

        class DictModel(nn.Module):
            """Model that accepts **kwargs like HF models."""
            def __init__(self):
                super().__init__()
                self.encoder = nn.Linear(10, 32)
                self.classifier = nn.Linear(32, 5)

            def forward(self, input_values=None, **kwargs):
                return self.classifier(self.encoder(input_values))

        model = DictModel()
        x = torch.randn(20, 10)
        y = torch.randint(0, 5, (20,))

        def dict_collate(batch):
            inputs = torch.stack([b[0] for b in batch])
            labels = torch.stack([b[1] for b in batch])
            return {"input_values": inputs, "labels": labels}

        ds = TensorDataset(x, y)
        dl = DataLoader(ds, batch_size=8, collate_fn=dict_collate)

        feats, labels = extract_features(model, dl, layer_name="encoder")
        assert feats.shape[0] == 20

    def test_dict_batch_no_mutation(self):
        """batch.get() should not mutate the input dict."""
        from growt_huggingface.extractor import _unpack_batch

        batch = {"pixel_values": torch.randn(4, 10), "labels": torch.tensor([0, 1, 2, 3])}
        original_keys = set(batch.keys())
        _unpack_batch(batch, torch.device("cpu"))
        assert set(batch.keys()) == original_keys, "batch dict was mutated!"

    def test_3d_output_cls_token(self):
        """3D output [B, seq, D] should extract CLS token (index 0)."""

        class Seq2SeqModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Linear(10, 32)

            def forward(self, x):
                # Simulate transformer output: [B, seq_len, D]
                h = self.encoder(x)
                return h.unsqueeze(1).expand(-1, 5, -1)

        model = Seq2SeqModel()
        x = torch.randn(8, 10)
        y = torch.zeros(8, dtype=torch.long)
        dl = DataLoader(TensorDataset(x, y), batch_size=4)

        feats, _ = extract_features(model, dl, layer_name="encoder")
        assert feats.shape == (8, 32)


# ---------------------------------------------------------------------------
# Callback tests
# ---------------------------------------------------------------------------

class TestGrowtTrainerCallback:

    @patch("growt_huggingface.callback.GrowtClient")
    def test_callback_init(self, mock_client_cls):
        cb = GrowtTrainerCallback(api_key="test_key")
        mock_client_cls.assert_called_once_with(
            api_url="https://api.transferoracle.ai", api_key="test_key",
        )
        assert cb.last_audit is None
        assert cb.last_metrics is None
        assert cb.audit_history == []

    @patch("growt_huggingface.callback.GrowtClient")
    def test_on_train_end_calls_api(
        self, mock_client_cls, simple_model, dataloader,
        mock_audit_result, mock_metrics_result,
    ):
        client = MagicMock()
        client.audit_transfer.return_value = MagicMock(
            diagnosis="SAFE", safe_to_deploy=True, transfer_oracle=0.92,
            coverage_pct=0.85, classes_at_risk=[], recommendations=["Good"],
            n_flagged_samples=0, report="OK", raw={},
        )
        client.metrics_compare.return_value = MagicMock(
            sqnr_db=22.5, cosine_mean=0.98, rank_correlation=0.95,
        )
        mock_client_cls.return_value = client

        cb = GrowtTrainerCallback(
            api_key="test", train_dataloader=dataloader, fail_on_red_flag=False,
        )

        state = MagicMock()
        state.epoch = 5.0

        cb.on_train_end(
            args=MagicMock(output_dir="/tmp/test"),
            state=state,
            control=MagicMock(),
            model=simple_model,
            eval_dataloader=dataloader,
        )

        assert client.audit_transfer.called
        assert cb.last_audit is not None
        assert cb.last_audit.diagnosis == "SAFE"

    @patch("growt_huggingface.callback.GrowtClient")
    def test_red_flag_raises(self, mock_client_cls, simple_model, dataloader):
        client = MagicMock()
        client.audit_transfer.return_value = MagicMock(
            diagnosis="RED_FLAG", safe_to_deploy=False, transfer_oracle=0.45,
            coverage_pct=0.3, classes_at_risk=["dog", "cat"],
            recommendations=["Retrain"], n_flagged_samples=10,
            report="Model degraded", raw={},
        )
        client.metrics_compare.return_value = MagicMock(
            sqnr_db=5.0, cosine_mean=0.6, rank_correlation=0.4,
        )
        mock_client_cls.return_value = client

        cb = GrowtTrainerCallback(
            api_key="test", train_dataloader=dataloader, fail_on_red_flag=True,
        )

        with pytest.raises(RuntimeError, match="RED_FLAG"):
            cb.on_train_end(
                args=MagicMock(output_dir="/tmp/test"),
                state=MagicMock(epoch=1.0),
                control=MagicMock(),
                model=simple_model,
                eval_dataloader=dataloader,
            )

    @patch("growt_huggingface.callback.GrowtClient")
    def test_model_card_written(
        self, mock_client_cls, simple_model, dataloader, tmp_path,
    ):
        client = MagicMock()
        client.audit_transfer.return_value = MagicMock(
            diagnosis="SAFE", safe_to_deploy=True, transfer_oracle=0.92,
            coverage_pct=0.85, classes_at_risk=[], recommendations=["Good"],
            n_flagged_samples=0, report="OK", raw={},
        )
        client.metrics_compare.return_value = MagicMock(
            sqnr_db=22.5, cosine_mean=0.98, rank_correlation=0.95,
        )
        mock_client_cls.return_value = client

        cb = GrowtTrainerCallback(
            api_key="test", train_dataloader=dataloader,
            attach_to_model_card=True, fail_on_red_flag=False,
        )

        args = MagicMock(output_dir=str(tmp_path))

        # Simulate on_train_end then on_push_begin
        cb.on_train_end(
            args=args, state=MagicMock(epoch=1.0), control=MagicMock(),
            model=simple_model, eval_dataloader=dataloader,
        )
        cb.on_push_begin(
            args=args, state=MagicMock(), control=MagicMock(),
        )

        card_path = tmp_path / "README.md"
        assert card_path.exists()
        content = card_path.read_text()
        assert "Growt Structural Audit" in content
        assert "SAFE" in content

        json_path = tmp_path / "growt_audit.json"
        assert json_path.exists()
        data = json.loads(json_path.read_text())
        assert data["diagnosis"] == "SAFE"

    def test_no_train_dataloader_raises(self, simple_model):
        cb = GrowtTrainerCallback(api_key="test")
        with pytest.raises(ValueError, match="No train_dataloader"):
            cb.on_train_end(
                args=MagicMock(output_dir="/tmp"),
                state=MagicMock(epoch=1.0),
                control=MagicMock(),
                model=simple_model,
            )

    def test_callback_is_trainer_callback_subclass(self):
        """When transformers is installed, should be a TrainerCallback subclass."""
        try:
            from transformers import TrainerCallback
            assert issubclass(GrowtTrainerCallback, TrainerCallback)
        except ImportError:
            pytest.skip("transformers not installed")
