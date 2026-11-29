# syntax=docker/dockerfile:1
# ============================================================
# FYP RUNPOD DOCKER IMAGE
#
# 1. iLLaDA inference       - Python 3.12
# 2. AgentBoard / BabyAI    - Python 3.8
# 3. SDAR-8B inference      - Python 3.12
#
# Base: PyTorch 2.8.0 / CUDA 12.8
# GPU: NVIDIA A40
#
# Research files and model weights are stored on /workspace.
# ============================================================

FROM runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV MAMBA_ROOT_PREFIX=/opt/fyp/mamba \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/workspace/.cache/huggingface \
    HF_HUB_CACHE=/workspace/.cache/huggingface/hub \
    HF_HUB_ENABLE_HF_TRANSFER=0 \
    HF_MODULES_CACHE=/tmp/sdar-transformers-modules \
    ALFWORLD_DATA=/workspace/sdar-alfworld/alfworld-data

# ============================================================
# 1. VERIFY BASE IMAGE
# ============================================================

RUN python -c \
    "import torch; \
     assert torch.__version__.startswith('2.8.0'), \
     torch.__version__"

# ============================================================
# 2. SYSTEM DEPENDENCIES
# ============================================================


# ============================================================
# 2. VERIFY SYSTEM DEPENDENCIES
#
# Required utilities are already provided by the
# RunPod PyTorch 2.8 / CUDA 12.8 base image.
#
# Avoid unnecessary apt-get update network failures.
# ============================================================

RUN set -eux; \
    command -v curl; \
    command -v bzip2; \
    test -s /etc/ssl/certs/ca-certificates.crt; \
    echo "System dependencies verified"


# ============================================================
# 3. ILLADA PYTHON ENVIRONMENT
#
# Existing working environment.
# Do not change its Transformers version.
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
# 4. MICROMAMBA
#
# Used for AgentBoard Python 3.8.
# ============================================================

RUN curl -fLsS \
      https://micro.mamba.pm/api/micromamba/linux-64/latest \
      | tar -xj -C /usr/local/bin \
          --strip-components=1 bin/micromamba && \
    micromamba create -y \
      -p /opt/fyp/agentboard-env \
      -c conda-forge \
      python=3.8.20 \
      pip=24.3.1

# ============================================================
# 5. AGENTBOARD / BABYAI DEPENDENCIES
#
# Existing working environment.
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
# 6. SDAR-8B STANDALONE INFERENCE ENVIRONMENT
#
# New isolated environment.
#
# Reuses PyTorch 2.8.0 + CUDA 12.8 from the base image.
# Does not replace iLLaDA or AgentBoard dependencies.
# ============================================================

RUN python -m venv \
      --system-site-packages /opt/fyp/sdar-venv

# ============================================================
# 7. SDAR PYTHON DEPENDENCIES
#
# Transformers 4.57.1 is used by the SDAR checkpoint.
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
# 8. FLASHATTENTION 2.8.3
#
# Prebuilt wheel matching:
# - Linux x86_64
# - Python 3.12
# - PyTorch 2.8
# - CUDA 12
# - CXX11 ABI TRUE
#
# Avoids compiling FlashAttention from source.
# ============================================================

RUN set -eux; \
    WHEEL="flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"; \
    curl -fL --retry 3 \
      "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/${WHEEL//+/%2B}" \
      -o "/tmp/${WHEEL}"; \
    echo "f25da18657a87fc83dc1bfb8b7751b82246e9db355510226b674fd437c34b5fb  /tmp/${WHEEL}" \
      | sha256sum -c -; \
    /opt/fyp/sdar-venv/bin/python -m pip install \
      --no-cache-dir \
      --no-deps \
      "/tmp/${WHEEL}"; \
    rm -f "/tmp/${WHEEL}"

# ============================================================
# 9. MINIMAL VERL COMPATIBILITY HELPER
#
# The SDAR checkpoint imports:
#
# from verl.workers.actor.utils import _triton_available
#
# This provides only that verified helper.
# It is NOT the full VERL training framework.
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
# 10. VERIFY ILLADA ENVIRONMENT
# ============================================================

RUN /opt/fyp/illada-venv/bin/python -c \
      "import torch, transformers, accelerate; \
       assert transformers.__version__ == '4.53.2'; \
       print('iLLaDA environment verified')"

# ============================================================
# 11. VERIFY AGENTBOARD / BABYAI ENVIRONMENT
# ============================================================

RUN /opt/fyp/agentboard-env/bin/python -c \
      "import gym, gymnasium, minigrid; \
       print('AgentBoard environment verified')"

# ============================================================
# 12. ALFWORLD / TEXTWORLD ENVIRONMENT DEPENDENCIES
#
# These live in the SDAR image, NOT on the FUSE global volume.
# The actual ALFWorld game data remains on /workspace.
#
# A constraint file prevents the new resolver run from changing
# the pre-validated CUDA PyTorch, Transformers, or FlashAttention.
# No ALFWorld game files are downloaded during image build.
# ============================================================

RUN printf '%s\n' \
      'torch==2.8.0' \
      'transformers==4.57.1' \
      'flash-attn==2.8.3' \
      > /tmp/sdar-runtime-constraints.txt && \
    /opt/fyp/sdar-venv/bin/python -m pip install \
      --no-cache-dir \
      --prefer-binary \
      --constraint /tmp/sdar-runtime-constraints.txt \
      "alfworld==0.4.2" \
      "gymnasium==0.29.1" \
      "stable-baselines3==2.6.0" \
      "textworld[pddl]==1.8.0" && \
    rm /tmp/sdar-runtime-constraints.txt

# ============================================================
# 13. VERIFY SDAR / ALFWORLD DEPENDENCIES WITHOUT GPU
#
# Do not import flash_attn.ops.triton.layer_norm here:
# its GPU-dependent import failed in GitHub Actions.
# ============================================================

RUN /opt/fyp/sdar-venv/bin/python -c \
    "import importlib.metadata as md; \
     import torch, transformers, flash_attn, alfworld, textworld, gymnasium; \
     from alfworld.agents.environment import get_environment; \
     from verl.workers.actor.utils import _triton_available; \
     from transformers.modeling_layers import GradientCheckpointingLayer; \
     from transformers.integrations import use_kernel_forward_from_hub; \
     assert torch.__version__.startswith('2.8.0'), torch.__version__; \
     assert transformers.__version__ == '4.57.1'; \
     assert flash_attn.__version__ == '2.8.3'; \
     assert md.version('alfworld') == '0.4.2'; \
     assert md.version('textworld') == '1.8.0'; \
     assert md.version('gymnasium') == '0.29.1'; \
     assert md.version('stable-baselines3') == '2.6.0'; \
     print('BUILD-TIME SDAR + ALFWORLD CHECK PASSED')"

# ============================================================
# 14. CLEAN MICROMAMBA CACHE
# ============================================================

RUN micromamba clean -a -y

# ============================================================
# 15. EXISTING ILLADA SERVER STARTUP
#
# Preserve existing RunPod pre-start hook.
# ============================================================

COPY post_start.sh /pre_start.sh

RUN chmod 755 /pre_start.sh

# ============================================================
# 16. GLOBAL VOLUME
#
# Existing files:
#   /workspace/AgentBoard
#   /workspace/illada-poc
#
# New SDAR experiment:
#   /workspace/sdar-alfworld/models
#   /workspace/sdar-alfworld/results
#   /workspace/sdar-alfworld/scripts
#   /workspace/sdar-alfworld/alfworld-data
#
# No model weights are included in this Docker image.
#
# Preserve the RunPod base image's startup configuration.
# ============================================================
