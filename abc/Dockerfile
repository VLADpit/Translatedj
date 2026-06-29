FROM cr.yandex/crp2q2b12lka2f8enigt/pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime


RUN apt-get update && apt-get install -y build-essential


RUN pip install --no-cache-dir \
    transformers==4.35.0 \
    accelerate==0.24.1 \
    sentencepiece==0.1.99 \
    safetensors==0.4.0 \
    protobuf==3.20.3 \
    peft==0.19.1

WORKDIR /workspace

COPY . .

CMD ["python3", "solution.py"]