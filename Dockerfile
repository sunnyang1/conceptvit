# Multi-stage build for ConceptViT inference service
# Base image: CUDA 12.1 development environment on Ubuntu 22.04
FROM nvidia/cuda:12.1.0-devel-ubuntu22.04

# Prevent interactive prompts during apt installs
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PIP_NO_CACHE_DIR=1

# Install Python 3.10, pip, git, and build essentials
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    python3-pip \
    git \
    build-essential \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Ensure python3 points to python3.10
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.10 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.10 1

# Upgrade pip, setuptools, wheel
RUN python -m pip install --upgrade pip setuptools wheel

# Install PyTorch 2.1.2 with CUDA 12.1 support
RUN pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121

# Set working directory
WORKDIR /app

# Copy the entire project into the container
COPY . /app/

# Install ConceptViT in editable mode
RUN pip install -e ".[wandb]"

# Expose the FastAPI inference port
EXPOSE 8000

# Default command: start the inference server
CMD ["conceptvit", "serve", "start", "--config", "configs/deploy/edge.yaml"]
