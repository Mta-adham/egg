FROM pytorch/pytorch:2.9.0-cuda12.8-cudnn9-runtime

# Keep Python output unbuffered
ENV PYTHONUNBUFFERED=1

# Install necessary system packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    wget \
    zip \
    unzip \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# (Optional) Upgrade pip and install conda if needed
RUN pip install --no-cache-dir --upgrade pip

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
