FROM python:3.11.14-slim-bookworm

ENV PYTHONUNBUFFERED=1

# Install necessary system packages
RUN apt-get update && apt-get install -y --no-install-recommends bzip2 wget tar gzip procps && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip

# Install CPU-only PyTorch
RUN pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cpu

# Create working directories
RUN mkdir -p /workspaces /data /app

# Set the working directory
WORKDIR /app

# Copy and install base requirements
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

# Copy and install extra requirements
COPY requirements_extra.txt /app/
RUN pip install --no-cache-dir -r requirements_extra.txt

# Copy the rest of your application
COPY ./core/ /app/core/
