# Sandbox for running LeetCodeDataset tests and model-generated code (experiments/protocol.md, Generation study).
# Run only with the flags in experiments/src/sandbox.py (no network, read-only, non-root, resource limits).
FROM python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
RUN pip install --no-cache-dir sortedcontainers==2.4.0
USER 65534:65534
WORKDIR /tmp
