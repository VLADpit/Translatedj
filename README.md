# Решения для машинного перевода (EN-RU & RU-AB)

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-red?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.35+-yellow?logo=huggingface&logoColor=white)](https://huggingface.co/docs/transformers)
[![PEFT](https://img.shields.io/badge/PEFT-0.19+-orange)](https://huggingface.co/docs/peft)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Репозиторий содержит два независимых пайплайна для машинного перевода, упакованных в Docker-контейнер и созданных во время соревнования тренировок Data Dojo 
Проект разделён на две основные директории, каждая из которых решает свою задачу:
1. **EN -> RU**: Перевод с английского на русский с использованием большой языковой модели (Gemma)
2. **RU -> AB**: Перевод с русского на абхазский с использованием дообученной Seq2Seq модели (NLLB + LoRA)


## Docker

Для запуска на проверяющем сервере используется Docker. Образ базируется на `pytorch:2.8.0-cuda12.6`.

### Сборка образа
```bash
docker build -t translation-solution .
```

### Запуск контейнера
```bash
docker run --gpus all --rm -v $(pwd)/data:/workspace/data translation-solution
```


##  Формат данных

### Входные данные (`input.pickle`)
Файл может быть представлен в виде списка словарей или словаря:
```python
# Вариант 1 (Список)
[
    {"rid": 1, "src": "Hello, how are you?"},
    {"rid": 2, "src": "Привет, как дела?"} # Для RU->AB
]

# Вариант 2 (Словарь)
{
    1: "Hello, how are you?",
    2: "Привет, как дела?"
}
```

### Выходные данные (`output.json`)
Результат всегда сохраняется в формате JSON-массива:
```json
[
    {"rid": 1, "translation": "Привет, как ты?"},
    {"rid": 2, "translation": "Бзиала уаабеи..."}
]
```

---

## Зависимости
Основные библиотеки (устанавливаются в `Dockerfile`):
- `transformers`
- `accelerate`
- `peft`
- `sentencepiece`
- `safetensors`
- `protobuf`

---