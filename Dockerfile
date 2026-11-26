# CPU image by default. For an NVIDIA GPU build with
#   docker build --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu134 -t repcount:gpu .
# and run with --gpus all.
FROM python:3.13-slim

