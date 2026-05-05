"""HuggingFace Hub integration — audit models already on the Hub.

IMPORTANT — IP protection:
Downloads model, extracts features locally, sends vectors to Growt API.
ALL analysis happens server-side. No engine code in this package.
"""

from __future__ import annotations

import json
import logging
from typing import Optional

from growt_client import AuditResult, GrowtClient, MetricsResult, format_audit_report

logger = logging.getLogger("growt_huggingface")


def audit_hub_model(
    repo_id: str,
    dataset_name: str,
    dataset_split: str = "test",
    api_key: Optional[str] = None,
    api_url: str = "https://api.transferoracle.ai",
    layer_name: Optional[str] = None,
    max_samples: int = 5000,
    update_card: bool = False,
    hf_token: Optional[str] = None,
) -> dict:
    """Audit a model from the HuggingFace Hub.

    Downloads model + dataset, extracts features, runs Growt audit.
    Optionally updates the model card with audit results.

    Args:
        repo_id: HuggingFace model repo (e.g. "google/vit-base-patch16-224").
        dataset_name: HuggingFace dataset name (e.g. "imagenet-1k").
        dataset_split: Dataset split to use.
        api_key: Growt API key.
        api_url: Growt API base URL.
        layer_name: Layer for feature extraction.
        max_samples: Maximum samples.
        update_card: If True, update the model card on Hub.
        hf_token: HuggingFace token (for card updates).

    Returns:
        Dict with diagnosis, coverage, classes_at_risk, metrics.
    """
    try:
        from transformers import AutoModel
        from datasets import load_dataset
        from torch.utils.data import DataLoader
        import torch
    except ImportError as e:
        raise ImportError(
            "audit_hub_model requires: pip install growt-huggingface[all] datasets"
        ) from e

    from growt_huggingface.extractor import extract_features

    client = GrowtClient(api_url=api_url, api_key=api_key)

    # Load model
    logger.info("[Growt] Loading model %s...", repo_id)
    model = AutoModel.from_pretrained(repo_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    # Load dataset
    logger.info("[Growt] Loading dataset %s[%s]...", dataset_name, dataset_split)
    ds = load_dataset(dataset_name, split=dataset_split)

    # Processor — instantiated once, not per-batch
    from transformers import AutoImageProcessor
    image_processor = AutoImageProcessor.from_pretrained(repo_id)

    def collate_fn(batch):
        images = [item["image"] for item in batch]
        labels = torch.tensor([item["label"] for item in batch])
        inputs = image_processor(images=images, return_tensors="pt")
        return inputs, labels

    dl = DataLoader(ds, batch_size=32, collate_fn=collate_fn, num_workers=0)

    # Extract features
    logger.info("[Growt] Extracting features...")
    feats, labels = extract_features(
        model, dl, layer_name=layer_name, max_samples=max_samples,
    )

    # Run audit (same features as train and deploy for Hub models)
    logger.info("[Growt] Running structural audit...")
    audit = client.audit_transfer(
        features_train=feats.tolist(),
        labels_train=labels.tolist(),
        features_deploy=feats.tolist(),
    )

    metrics = client.metrics_compare(
        features_reference=feats.tolist(),
        features_compare=feats.tolist(),
        labels_reference=labels.tolist(),
    )

    print(format_audit_report(audit, metrics, title=f"GROWT AUDIT: {repo_id}"))

    # Update model card on Hub
    if update_card and hf_token:
        _update_hub_card(repo_id, audit, metrics, hf_token)

    return {
        "diagnosis": audit.diagnosis,
        "safe_to_deploy": audit.safe_to_deploy,
        "transfer_oracle": audit.transfer_oracle,
        "coverage_pct": audit.coverage_pct,
        "classes_at_risk": audit.classes_at_risk,
        "recommendations": audit.recommendations,
        "cosine_mean": metrics.cosine_mean,
        "sqnr_db": metrics.sqnr_db,
    }


def _update_hub_card(
    repo_id: str,
    audit: AuditResult,
    metrics: Optional[MetricsResult],
    hf_token: str,
) -> None:
    """Update model card metadata on HuggingFace Hub."""
    try:
        from huggingface_hub import metadata_update
    except ImportError:
        logger.warning("[Growt] huggingface-hub not installed — skipping card update")
        return

    metadata = {
        "tags": ["growt-audited"],
        "growt_diagnosis": audit.diagnosis,
        "growt_safe_to_deploy": audit.safe_to_deploy,
        "growt_transfer_oracle": audit.transfer_oracle,
        "growt_coverage_pct": audit.coverage_pct,
    }
    if audit.classes_at_risk:
        metadata["growt_classes_at_risk"] = audit.classes_at_risk

    try:
        metadata_update(
            repo_id=repo_id,
            metadata=metadata,
            token=hf_token,
            overwrite=False,
            commit_message="Add Growt structural audit results",
        )
        logger.info("[Growt] Model card updated on Hub for %s", repo_id)
    except Exception as e:
        logger.warning("[Growt] Failed to update Hub card: %s", e)
