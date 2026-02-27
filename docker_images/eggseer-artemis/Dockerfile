FROM python:3.11.14-slim-bookworm

RUN apt-get update \
  && apt-get install -y --no-install-recommends curl ca-certificates \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN curl -L --digest -u "Artemis_User:Artemis_Custom_Runner_2025" \
  "https://files.artemis.turintech.ai/tools-bundle/artemis-tools-installer-3.1.1.sh" \
  -o installer.sh && chmod +x installer.sh && ./installer.sh

SHELL ["/bin/bash", "-lc"]


WORKDIR /app/artemis-tools-3.1.1

COPY ./docker_images/eggseer-artemis/.env.credentials /app/artemis-tools-3.1.1/
