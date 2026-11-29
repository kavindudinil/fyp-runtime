# ============================================================
# FYP RUNPOD DOCKER IMAGE
#
# Environments:
#   1. iLLaDA inference       - Python 3.12
#   2. AgentBoard / BabyAI    - Python 3.8
#   3. SDAR-8B inference      - Python 3.12
#
# Base: PyTorch 2.8.0 / CUDA 12.8
# Target GPU: NVIDIA A40
#
# Research code and model checkpoints remain on /workspace.
# ============================================================

FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV MAMBA_ROOT_PREFIX=/opt/fyp/mamba \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/.cache/huggingface \
    HF_HUB_CACHE=/workspace/.cache/huggingface/hub \
    HF_HUB_ENABLE_HF_TRANSFER=0

# ============================================================
# 1. VERIFY BASE IMAGE (no GPU required at build time)
# ============================================================

RUN python -c \
      "import torch; \
       assert torch.__version__.startswith('2.8.0'), torch.__version__; \
       assert torch.version.cuda == '12.8', torch.version.cuda"

# ============================================================
# 2. VERIFY SYSTEM UTILITIES
#
# These packages were already present in the tested base image.
# Avoid an unnecessary apt-get update, which previously failed
# when Ubuntu's HTTP package repositories were unreachable.
# ============================================================

RUN set -eux; \
    command -v curl; \
    command -v bzip2; \
    test -s /etc/ssl/certs/ca-certificates.crt; \
    echo "System utilities verified"

# ============================================================
# 3. ILLADA INFERENCE ENVIRONMENT (preserved)
# ============================================================

RUN python -m venv \
      --system-site-packages /opt/fyp/illada-venv && \
    /opt/fyp/illada-venv/bin/python -m pip install \
      --no-cache-dir \
      transformers==4.53.2 \
      accelerate==1.15.0 \
      huggingface-hub==0.36.2 \
      safetensors==0.8.0 \
      fastapi==0.165.0 \
      uvicorn==0.54.0 \
      einops==0.8.2 \
      sentencepiece==0.2.3 \
      protobuf==7.36.2 \
      requests

# ============================================================
# 4. MICROMAMBA FOR AGENTBOARD PYTHON 3.8 (preserved)
# ============================================================

RUN curl -fLsS \
      https://micro.mamba.pm/api/micromamba/linux-64/latest \
      | tar -xj -C /usr/local/bin --strip-components=1 bin/micromamba && \
    micromamba create -y \
      -p /opt/fyp/agentboard-env \
      -c conda-forge \
      python=3.8.20 \
      pip=24.3.1

# ============================================================
# 5. AGENTBOARD / BABYAI DEPENDENCIES (preserved)
# ============================================================

RUN /opt/fyp/agentboard-env/bin/python -m pip install \
      --no-cache-dir \
      numpy==1.24.4 \
      gym==0.24.0 \
      gymnasium==0.29.1 \
      minigrid==2.3.0 \
      matplotlib==3.7.5 \
      pygame==2.5.2 \
      Pillow==10.4.0 \
      requests==2.32.4 \
      PyYAML==6.0.3 \
      python-dotenv==1.0.1 \
      tqdm==4.70.1 \
      jsonlines==4.0.0

# ============================================================
# 6. CREATE THE ISOLATED SDAR-8B INFERENCE ENVIRONMENT
#
# Reuse the base-image PyTorch 2.8 / CUDA 12.8 installation.
# Do not modify the existing iLLaDA or AgentBoard environments.
# ============================================================

RUN python -m venv \
      --system-site-packages /opt/fyp/sdar-venv

# Check wheel compatibility BEFORE installing dependencies.
# This uses PyTorch metadata and does not access an NVIDIA GPU.
RUN /opt/fyp/sdar-venv/bin/python -c \
      "import sys, torch; \
       assert sys.version_info[:2] == (3, 12), sys.version; \
       assert torch.__version__.startswith('2.8.0'), torch.__version__; \
       assert torch.version.cuda == '12.8', torch.version.cuda; \
       assert bool(torch._C._GLIBCXX_USE_CXX11_ABI)"

# ============================================================
# 7. INSTALL SDAR PYTHON DEPENDENCIES
# ============================================================

RUN /opt/fyp/sdar-venv/bin/python -m pip install \
      --no-cache-dir \
      transformers==4.57.1 \
      accelerate==1.15.0 \
      huggingface-hub==0.36.2 \
      safetensors==0.8.0 \
      einops==0.8.2 \
      sentencepiece==0.2.3 \
      ninja \
      packaging \
      psutil

# ============================================================
# 8. INSTALL FLASHATTENTION 2.8.3
#
# Prebuilt Linux x86_64 wheel matching Python 3.12,
# PyTorch 2.8, CUDA 12, and CXX11 ABI TRUE.
# Verified SHA-256 from the previous successful build attempt.
# ============================================================

RUN set -eux; \
    WHEEL="flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"; \
    curl -fL --retry 3 \
      "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/${WHEEL//+/%2B}" \
      -o "/tmp/${WHEEL}"; \
    echo "f25da18657a87fc83dc1bfb8b7751b82246e9db355510226b674fd437c34b5fb  /tmp/${WHEEL}" \
      | sha256sum -c -; \
    /opt/fyp/sdar-venv/bin/python -m pip install \
      --no-cache-dir --no-deps "/tmp/${WHEEL}"; \
    rm -f "/tmp/${WHEEL}"

# ============================================================
# 9. MINIMAL VERL HELPER FOR STANDALONE SDAR INFERENCE
#
# The released model imports _triton_available from
# verl.workers.actor.utils. This reproduces that one helper;
# it is NOT a complete VERL installation for training.
# ============================================================

RUN set -eux; \
    SDAR_SITE=$(/opt/fyp/sdar-venv/bin/python -c \
      "import sysconfig; print(sysconfig.get_paths()['purelib'])"); \
    mkdir -p "${SDAR_SITE}/verl/workers/actor"; \
    touch \
      "${SDAR_SITE}/verl/__init__.py" \
      "${SDAR_SITE}/verl/workers/__init__.py" \
      "${SDAR_SITE}/verl/workers/actor/__init__.py"; \
    printf '%s\n' \
      'import os' \
      'import importlib.util' \
      '' \
      'def _triton_available() -> bool:' \
      '    if os.environ.get("TORCHDYNAMO_DISABLE", "0") not in ("0", ""):' \
      '        return False' \
      '    if importlib.util.find_spec("triton") is None:' \
      '        return False' \
      '    return True' \
      > "${SDAR_SITE}/verl/workers/actor/utils.py"

# ============================================================
# 10. VERIFY ALL THREE ENVIRONMENTS
#
# IMPORTANT: Do not import flash_attn.ops.triton.layer_norm
# here: that module queries the GPU during import. GitHub
# Actions' standard Docker builder has no accessible NVIDIA GPU.
# Test the GPU-dependent import on RunPod after deployment.
# ============================================================

RUN /opt/fyp/illada-venv/bin/python -c \
      "import torch, transformers, accelerate; \
       assert transformers.__version__ == '4.53.2'; \
       print('iLLaDA environment verified')"

RUN /opt/fyp/agentboard-env/bin/python -c \
      "import gym, gymnasium, minigrid; \
       print('AgentBoard / BabyAI environment verified')"

RUN /opt/fyp/sdar-venv/bin/python -c \
      "import torch, transformers, flash_attn, einops; \
       from verl.workers.actor.utils import _triton_available; \
       from transformers.modeling_layers import GradientCheckpointingLayer; \
       from transformers.integrations import use_kernel_forward_from_hub; \
       assert torch.__version__.startswith('2.8.0'); \
       assert transformers.__version__ == '4.57.1'; \
       assert flash_attn.__version__ == '2.8.3'; \
       print('SDAR build-time verification passed'); \
       print('PyTorch:', torch.__version__); \
       print('Transformers:', transformers.__version__); \
       print('FlashAttention:', flash_attn.__version__)"

# ============================================================
# 11. CLEAN MICROMAMBA CACHE
# ============================================================

RUN micromamba clean -a -y

# ============================================================
# 12. PRESERVE EXISTING RUNPOD STARTUP HOOK
# ============================================================

COPY post_start.sh /pre_start.sh
RUN chmod 755 /pre_start.sh

# Models, research source files, and experiment outputs remain
# on the mounted /workspace Global Volume (not in this image).
# Preserve the RunPod base image startup configuration.
