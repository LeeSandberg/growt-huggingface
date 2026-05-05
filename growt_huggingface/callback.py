"""HuggingFace Transformers TrainerCallback for Growt structural auditing.

IMPORTANT — IP protection:
This callback extracts feature vectors and sends them to the Growt API.
ALL structural analysis happens server-side via the Growt API.
No engine code is included in this package.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional

from torch.utils.data import DataLoader

from growt_client import (
    AuditResult,
    GrowtClient,
    MetricsResult,
    format_audit_report,
    format_training_trajectory,
)
from growt_huggingface.extractor import extract_features

logger = logging.getLogger("growt_huggingface")


try:
    from transformers import TrainerCallback as _TrainerCallbackBase
except ImportError:
    _TrainerCallbackBase = object  # type: ignore[misc,assignment]


class GrowtTrainerCallback(_TrainerCallbackBase):
    """Growt structural audit callback for HuggingFace Transformers Trainer.

    Runs a transfer audit after training and optionally attaches results
    to the model card before ``push_to_hub``.

    Usage::

        from growt_huggingface import GrowtTrainerCallback

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            callbacks=[GrowtTrainerCallback(api_key="growt_...")],
        )
        trainer.train()

    Args:
        api_key: Growt API key. Required.
        api_url: Growt API base URL.
        layer_name: Dot-separated layer name for feature extraction.
            If None, auto-detects the encoder/penultimate layer.
        fail_on_red_flag: Raise an error if diagnosis is RED_FLAG.
        max_samples: Maximum samples for feature extraction.
        audit_every_n_epochs: Run periodic audits (0 = final only).
        attach_to_model_card: Write audit results to README.md before push.
        train_dataloader: Explicit train dataloader. If None, uses trainer's.
        deploy_dataloader: Explicit deploy dataloader. If None, uses eval set.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        api_url: str = "https://api.transferoracle.ai",
        layer_name: Optional[str] = None,
        fail_on_red_flag: bool = True,
        max_samples: int = 5000,
        audit_every_n_epochs: int = 0,
        attach_to_model_card: bool = True,
        train_dataloader: Optional[DataLoader] = None,
        deploy_dataloader: Optional[DataLoader] = None,
    ) -> None:
        self._client = GrowtClient(api_url=api_url, api_key=api_key)
        self._layer_name = layer_name
        self._fail_on_red_flag = fail_on_red_flag
        self._max_samples = max_samples
        self._audit_every_n = audit_every_n_epochs
        self._attach_to_card = attach_to_model_card
        self._train_dataloader = train_dataloader
        self._deploy_dataloader = deploy_dataloader
        self._audit_history: list[tuple[int, AuditResult]] = []
        self._last_audit: Optional[AuditResult] = None
        self._last_metrics: Optional[MetricsResult] = None

    @property
    def last_audit(self) -> Optional[AuditResult]:
        return self._last_audit

    @property
    def last_metrics(self) -> Optional[MetricsResult]:
        return self._last_metrics

    @property
    def audit_history(self) -> list[tuple[int, AuditResult]]:
        return list(self._audit_history)

    # ------------------------------------------------------------------
    # TrainerCallback hooks
    # ------------------------------------------------------------------

    def on_train_begin(self, args, state, control, **kwargs):
        if self._train_dataloader is None and "train_dataloader" in kwargs:
            self._train_dataloader = kwargs["train_dataloader"]

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        if self._audit_every_n <= 0:
            return
        epoch = int(state.epoch)
        if epoch > 0 and epoch % self._audit_every_n == 0:
            logger.info("[Growt] Periodic audit at epoch %d...", epoch)
            audit, _metrics = self._run_audit(model, kwargs)
            self._audit_history.append((epoch, audit))

    def on_train_end(self, args, state, control, model=None, **kwargs):
        logger.info("[Growt] Running final transfer audit...")
        audit, metrics = self._run_audit(model, kwargs)
        self._last_audit = audit
        self._last_metrics = metrics
        self._audit_history.append((int(state.epoch), audit))

        print(format_audit_report(audit, metrics, title="GROWT HUGGINGFACE AUDIT"))
        if len(self._audit_history) > 1:
            print(format_training_trajectory(self._audit_history))

        if self._fail_on_red_flag and audit.diagnosis == "RED_FLAG":
            raise RuntimeError(
                f"[Growt] Model flagged as RED_FLAG — unsafe to deploy.\n{audit.report}"
            )

    def on_push_begin(self, args, state, control, model=None, **kwargs):
        if not self._attach_to_card or self._last_audit is None:
            return
        self._write_model_card(args.output_dir)

    # ------------------------------------------------------------------
    # Core audit logic
    # ------------------------------------------------------------------

    def _run_audit(
        self, model, kwargs: dict,
    ) -> tuple[AuditResult, Optional[MetricsResult]]:
        train_dl = self._train_dataloader or kwargs.get("train_dataloader")
        deploy_dl = self._deploy_dataloader or kwargs.get("eval_dataloader")

        if train_dl is None:
            raise ValueError(
                "[Growt] No train_dataloader available. Pass it to the callback "
                "constructor or ensure the Trainer provides it."
            )
        if deploy_dl is None:
            logger.info("[Growt] No deploy_dataloader — using train set as proxy.")
            deploy_dl = train_dl

        train_feats, train_labels = extract_features(
            model, train_dl,
            layer_name=self._layer_name, max_samples=self._max_samples,
        )
        deploy_feats, deploy_labels = extract_features(
            model, deploy_dl,
            layer_name=self._layer_name, max_samples=self._max_samples,
        )

        audit = self._client.audit_transfer(
            features_train=train_feats.tolist(),
            labels_train=train_labels.tolist(),
            features_deploy=deploy_feats.tolist(),
            labels_deploy=deploy_labels.tolist(),
        )

        metrics = None
        if len(train_feats) == len(deploy_feats):
            metrics = self._client.metrics_compare(
                features_reference=train_feats.tolist(),
                features_compare=deploy_feats.tolist(),
                labels_reference=train_labels.tolist(),
            )

        return audit, metrics

    # ------------------------------------------------------------------
    # Model card integration
    # ------------------------------------------------------------------

    def _write_model_card(self, output_dir: str) -> None:
        """Append Growt audit results to the model card."""
        audit = self._last_audit
        if audit is None:
            return

        card_path = Path(output_dir) / "README.md"
        growt_section = self._format_card_section(audit)

        if card_path.exists():
            content = card_path.read_text()
            if "## Growt Structural Audit" in content:
                return  # already present
            content += f"\n\n{growt_section}"
        else:
            content = growt_section

        card_path.write_text(content)
        logger.info("[Growt] Audit results written to %s", card_path)

        # Write machine-readable JSON alongside
        json_path = Path(output_dir) / "growt_audit.json"
        json_path.write_text(json.dumps(self._safe_audit_dict(audit), indent=2))

    def _format_card_section(self, audit: AuditResult) -> str:
        lines = [
            "## Growt Structural Audit",
            "",
            f"| Metric | Value |",
            f"|--------|-------|",
            f"| Diagnosis | **{audit.diagnosis}** |",
            f"| Transfer Oracle | {audit.transfer_oracle or 'N/A'} |",
            f"| Structural Coverage | {f'{audit.coverage_pct:.1%}' if audit.coverage_pct else 'N/A'} |",
            f"| Classes at Risk | {', '.join(audit.classes_at_risk) if audit.classes_at_risk else 'None'} |",
            "",
            f"*Audited by [TransferOracle Growt](https://transferoracle.ai)*",
        ]
        return "\n".join(lines)

    @staticmethod
    def _safe_audit_dict(audit: AuditResult) -> dict:
        """Return only safe-to-share audit fields (no raw API internals)."""
        return {
            "diagnosis": audit.diagnosis,
            "safe_to_deploy": audit.safe_to_deploy,
            "transfer_oracle": audit.transfer_oracle,
            "coverage_pct": audit.coverage_pct,
            "classes_at_risk": audit.classes_at_risk,
            "recommendations": audit.recommendations,
        }


