ARG BASE_IMAGE=python:3.11.2-slim-bullseye
FROM ${BASE_IMAGE}
WORKDIR /opt/fusion-ledger
COPY fusionledger/ fusionledger/
COPY examples/ examples/
COPY tests/ tests/
RUN python -c 'import sys; assert sys.version_info[:3] == (3, 11, 2)' && python -m compileall -q fusionledger examples tests
CMD ["python", "-B", "-m", "examples"]
