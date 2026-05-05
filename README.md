# growt-huggingface

Structural transfer audit for HuggingFace Transformers models.

Know if your fine-tuned model will actually work in deployment — before you ship it.

## Install

```bash
pip install growt-huggingface[all]
```

## Quick Start — TrainerCallback

```python
from transformers import Trainer, TrainingArguments
from growt_huggingface import GrowtTrainerCallback

trainer = Trainer(
    model=model,
    args=TrainingArguments(output_dir="./results", push_to_hub=True),
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    callbacks=[GrowtTrainerCallback(api_key="growt_your-key")],
)
trainer.train()
# Growt audits automatically after training
# Attaches results to model card before push_to_hub
```

## Quick Start — Audit a Hub Model

```python
from growt_huggingface import audit_hub_model

result = audit_hub_model(
    repo_id="google/vit-base-patch16-224",
    dataset_name="imagenet-1k",
    api_key="growt_your-key",
)
print(result["diagnosis"])  # SAFE / RED_FLAG / BAD_MODEL
```

## What It Does

1. Extracts feature vectors from your model (CLS token for transformers, penultimate layer for CNNs)
2. Sends vectors to the [Growt API](https://transferoracle.ai) for structural analysis
3. Returns diagnosis: SAFE, RED_FLAG, BAD_MODEL, or UNDERTRAINED
4. Identifies specific classes at risk of failure
5. Optionally writes audit results to HuggingFace Model Card

## Callback Options

```python
GrowtTrainerCallback(
    api_key="growt_...",                    # Required
    api_url="https://api.transferoracle.ai",  # API endpoint
    layer_name="encoder",                    # Auto-detected if omitted
    fail_on_red_flag=True,                   # Raise error on RED_FLAG
    max_samples=5000,                        # Samples for extraction
    audit_every_n_epochs=0,                  # 0 = final only
    attach_to_model_card=True,               # Write to README.md
)
```

## API Key

Get your free API key (1,000 credits/month) at [transferoracle.ai/growt/plugins](https://transferoracle.ai/growt/plugins).

## Other Growt Plugins

| Plugin | Platform | What |
|--------|----------|------|
| [growt-wandb](https://github.com/LeeSandberg/growt-wandb) | W&B | Training callback, artifact metadata, registry gate |
| [growt-modelopt](https://github.com/LeeSandberg/growt-modelopt) | NVIDIA | ModelOpt quantization audit |
| [growt-vllm](https://github.com/LeeSandberg/growt-vllm) | NVIDIA/AMD | vLLM inference monitor |
| [growt-triton](https://github.com/LeeSandberg/growt-triton) | NVIDIA | Triton Inference Server monitor |
| [growt-nemo](https://github.com/LeeSandberg/growt-nemo) | NVIDIA | NeMo / PyTorch Lightning callback |
| [growt-quark](https://github.com/LeeSandberg/growt-quark) | AMD | Quark quantization audit |
| [mlflow-growt](https://github.com/LeeSandberg/mlflow-growt) | MLflow | Evaluator + Model Registry gate |
| [growt-trt-validator](https://github.com/LeeSandberg/growt-trt-validator) | NVIDIA | TensorRT engine validator |
| [growt-tao](https://github.com/LeeSandberg/growt-tao) | NVIDIA | TAO Toolkit pipeline |
| [growt-client](https://github.com/LeeSandberg/growt-client) | Core | Python client library |

## License

MPL-2.0
