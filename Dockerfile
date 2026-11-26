# CPU image by default. For an NVIDIA GPU build with
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu134 -t repcount:gpu .
# and run with --gpus all.
FROM python:3.13-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

# OpenCV from pip needs these two system libraries
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# torch first, from the PyTorch index, so pip does not pull the default (larger) build
RUN pip install --no-cache-dir torch==2.15.0 torchvision==0.29.2 --index-url ${TORCH_INDEX}

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[video]" \
    && yolo settings sync=False

# weights are downloaded on first run into /work, mount it to keep them between runs
WORKDIR /work
ENTRYPOINT ["repcount"]
CMD ["--help"]
