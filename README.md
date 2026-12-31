# CondMSP: Condition-Informed and Resource-Aware Inorganic Materials Synthesis Planning

<p align="center">
  <a href="https://pytorch.org/">
    <img src="https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?logo=PyTorch&logoColor=white" alt="PyTorch" />
  </a>
  <a href="https://arxiv.org/abs/2610.15603">
    <img src="https://img.shields.io/badge/arXiv-2610.15603-b31b1b.svg" alt="arXiv" />
  </a>
  <a href="https://huggingface.co/HeewoongNoh/Llama-3.1-8B-CondMSP-adapters">
    <img src="https://img.shields.io/badge/Hugging%20Face-Model-ffd21e" alt="Hugging Face" />
  </a>
</p>

## Abstract

Materials synthesis planning (MSP) connects AI-driven materials discovery to experimental realization by proposing precursors, synthesis operations, and processing conditions for a target material. Existing approaches predict these components separately or in pairs and treat conditions only as a prediction target. Consequently, MSP remains centered on recipe prediction: it leaves unexplored how conditions can serve as process context for constructing synthesis routes, and it does not address which candidate routes should be executed under limited experimental resources. We propose CondMSP, which extends MSP from recipe prediction to execution-aware planning. CondMSP predicts temperature, time, and atmosphere by combining a joint predictor with variable-specific experts, and then uses these predictions both as process context, grounding the generation and retrieval of operation sequences, and as execution requirements, specifying which thermal stages can share a furnace run and at what cost. This specification is held fixed across all compared methods; within it, CondMSP ranks routes across precursor sets by a common utility and, under furnace budgets, jointly selects routes and allocates their thermal stages by constrained optimization. CondMSP improves condition and operation prediction and, under this shared constraint, raises reference-recipe recovery from 27.9% to 32.9% at three simulated furnace runs per target and from 34.7% to 40.0% at 30 trials, while a new evaluation set of 2,344 targets supports generalization beyond oxide-dominated training chemistry.

![CondMSP overview: condition prediction, condition-integrated SOP, and resource-aware planning](figures/overview.png)

## Environment

Python 3.10, PyTorch 2.3.1, and a CUDA-capable NVIDIA GPU. Package versions are pinned in [pyproject.toml](pyproject.toml).

```bash
git clone https://github.com/HeewoongNoh/CondMSP-Official.git
cd CondMSP-Official
conda env create -f environment.yml
conda activate condmsp
```

Access to `meta-llama/Meta-Llama-3.1-8B-Instruct` and Hugging Face authentication are required to load the base model.

## Inference

Download the SOP QLoRA adapter:

```bash
hf download HeewoongNoh/Llama-3.1-8B-CondMSP-adapters --include "sop/*" --local-dir checkpoints
```

Run inference on the test set:

```bash
python scripts/predict.py --task sop --adapter checkpoints/sop \
  --input data/sop_test_chat.jsonl --output outputs/sop_test.jsonl
```

`data/sop_test_chat.jsonl` contains the 918 test targets. Inputs are JSONL records with `id` and chat-format `messages`; SOP inputs include the target, precursors, and predicted conditions. Training datasets are not currently included.

## Training

Prepare training and validation chat JSONL files with assistant responses, then train on two GPUs:

```bash
accelerate launch --multi_gpu --num_processes 2 scripts/train.py \
  --task sop --train data/sop_train_chat.jsonl --valid data/sop_valid_chat.jsonl \
  --output checkpoints/sop
```

The same script supports `--task pp` and `--task conditions` with the corresponding data. Task-specific training settings are configured automatically.
