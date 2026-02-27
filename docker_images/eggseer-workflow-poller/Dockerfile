FROM python:3.11.14-slim-bookworm

ENV PYTHONUNBUFFERED=1

# Install necessary system packages
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        curl \
        unzip \
        bzip2 \
        wget \
        tar \
        gzip \
        procps \
        ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Install awscli v2 (optional but common for Fargate control scripts)
RUN curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip" && \
    unzip awscliv2.zip && \
    ./aws/install && \
    rm -rf aws awscliv2.zip



# Create working directories
RUN mkdir -p /workspaces /data /app

# Set the working directory
WORKDIR /app

# Upgrade pip
RUN pip install --no-cache-dir --upgrade pip

# Copy and install base requirements
COPY docker_images/eggseer-workflow-poller/requirements.txt /app/docker_images/eggseer-workflow-poller/requirements.txt
RUN pip install --no-cache-dir -r docker_images/eggseer-workflow-poller/requirements.txt

# Copy the rest of your application
COPY ./core/ /app/core/
COPY ./Dockerfile /app/
COPY ./requirements.txt /app/
COPY ./requirements_extra.txt /app/
COPY ./submit.py /app/



CMD ["/bin/bash"]
