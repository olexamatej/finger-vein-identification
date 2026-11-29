FROM docker.io/library/python:3.12-slim-bookworm

ARG PROJECT_DIR=src
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HOME=/tmp \
    XDG_CACHE_HOME=/tmp/.cache
WORKDIR /app

COPY requirements.txt .
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 p7zip-full \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY ${PROJECT_DIR}/pyproject.toml ${PROJECT_DIR}/uv.lock ${PROJECT_DIR}/setup.sh ./
COPY ${PROJECT_DIR}/src/ ./src/
COPY ${PROJECT_DIR}/scripts/ ./scripts/
COPY ${PROJECT_DIR}/configs/ ./configs/
COPY ${PROJECT_DIR}/docs/doku/generate_doc*.py ./docs/doku/

USER 10001:10001
ENTRYPOINT ["python", "scripts/infer.py"]
CMD ["--help"]
