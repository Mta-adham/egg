#!/usr/bin/env bash
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive

# apt basics
apt-get update
apt-get install -y --no-install-recommends \
  git \
  curl \
  ca-certificates \
  docker.io \
  less \
  unzip \
  nano
rm -rf /var/lib/apt/lists/*

# aws cli v2
curl -sS "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "/tmp/awscliv2.zip"
unzip -q /tmp/awscliv2.zip -d /tmp
/tmp/aws/install --update
rm -rf /tmp/aws /tmp/awscliv2.zip

# project setup
git config --global --add safe.directory /workspaces/eggseer
pip install -r requirements-dev.txt
pre-commit install
git config --global core.editor "nano"
