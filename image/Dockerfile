# 제출용 추론 이미지 (PyTorch 없음): TensorRT 10.13 런타임 + CUDA 런타임 API(cuda-bindings) + OpenCV + aiohttp
# 엔진은 L4 등 Ampere 이후 GPU 공용(hardware compatibility AMPERE_PLUS)으로 빌드한 것. TensorRT 버전은 빌드할 때와 같아야 한다.
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOME=/tmp CUDA_MODULE_LOADING=LAZY
RUN pip install "tensorrt-cu12-libs==10.13.3.9.post1" "tensorrt-cu12-bindings==10.13.3.9.post1" \
        "cuda-bindings==12.9.*" "numpy==2.2.6" "opencv-python-headless==4.12.0.88" \
        "aiohttp==3.12.15" "orjson==3.11.3" \
    && find / -name "libnvinfer_builder_resource*" -path "*site-packages*" -delete \
    && find / -name "libnvinfer_lean*" -path "*site-packages*" -delete \
    && find / -name "libnvinfer_dispatch*" -path "*site-packages*" -delete
WORKDIR /app
COPY prepost.py cuda_rt.py server.py /app/
COPY engines/ /app/engines/
USER 10001
EXPOSE 8080
CMD ["python", "/app/server.py"]
