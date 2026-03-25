# Fine-tuning и запуск модели с LoRA

Небольшой учебный проект для дообучения LLM через LoRA и последующего запуска чата локально.

Проект содержит:
- скрипт обучения: `fine_tuning/train.py`
- скрипт запуска чата: `inference/chat.py`
- пример датасета: `example_dataset.json`

## Структура

```text
.
├── fine_tuning/
│   ├── train.py
│   └── README.md
├── inference/
│   ├── chat.py
│   └── README.md
├── example_dataset.json
├── requirements.txt
└── README.md
```

## Рекомендуемая модель

Для этого проекта сейчас основной вариант:

- `Qwen/Qwen2.5-1.5B-Instruct`

Почему именно она:
- хорошо подходит для русского языка
- заметно умнее базовых `DialoGPT` и маленьких `gpt2`
- ещё остаётся достаточно лёгкой для учебного проекта
- нормально запускается на GPU с 8 GB VRAM при `--use_4bit`

Если нужен совсем лёгкий вариант:
- `Qwen/Qwen2.5-0.5B-Instruct`

## Установка

Если вы уже находитесь в `venv`:

```powershell
python -m pip install --upgrade pip
python -m pip install -r .\requirements.txt
```

Для GPU на Windows удобно поставить PyTorch с CUDA:

```powershell
python -m pip uninstall -y torch torchvision torchaudio
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r .\requirements.txt
```

Проверка:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')"
```

## Датасет

В репозитории уже есть пример: `example_dataset.json`.

Поддерживаются форматы:
- `{"text": "..."}`
- `{"instruction": "...", "output": "..."}`
- `{"prompt": "...", "completion": "..."}`
- `{"input": "...", "output": "..."}`

Для instruct-моделей проект теперь сам приводит примеры к chat-формату.

## Быстрый старт

### Обучение на GPU

Рекомендуемая команда для `Qwen/Qwen2.5-1.5B-Instruct`:

```powershell
python .\fine_tuning\train.py --model_name "Qwen/Qwen2.5-1.5B-Instruct" --dataset_path ".\example_dataset.json" --output_dir ".\fine_tuning\qwen25_15b_lora" --use_4bit --num_train_epochs 3 --per_device_train_batch_size 1 --gradient_accumulation_steps 4 --device cuda
```

### Обучение на CPU

CPU-режим возможен, но он будет заметно медленнее. Для CPU лучше брать более лёгкую модель:

```powershell
python .\fine_tuning\train.py --model_name "Qwen/Qwen2.5-0.5B-Instruct" --dataset_path ".\example_dataset.json" --output_dir ".\fine_tuning\qwen25_05b_lora_cpu" --num_train_epochs 1 --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --device cpu
```

### Smoke-test

Для быстрой технической проверки пайплайна можно использовать:

```powershell
python .\fine_tuning\train.py --model_name "sshleifer/tiny-gpt2" --dataset_path ".\example_dataset.json" --output_dir ".\fine_tuning\tmp_cpu_test" --num_train_epochs 1 --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --max_length 32 --device cpu
```

## Запуск чата после обучения

```powershell
python .\inference\chat.py --base_model "Qwen/Qwen2.5-1.5B-Instruct" --lora_model ".\fine_tuning\qwen25_15b_lora" --max_length 256
```

## Проверка, что LoRA реально влияет

На маленьком учебном датасете модель не обязана дословно повторять ответы из `example_dataset.json`. Чаще всего LoRA:
- смещает стиль ответа
- делает формулировки ближе к примерам
- усиливает нужный формат ответа

Чтобы проверить влияние честно, сравнивайте ответ:
- с LoRA
- без LoRA

И лучше отключать случайность:

```powershell
python .\inference\chat.py --base_model "Qwen/Qwen2.5-1.5B-Instruct" --lora_model ".\fine_tuning\qwen25_15b_lora" --max_length 256 --temperature 0
```

Для сравнения без LoRA:

```powershell
python .\inference\chat.py --base_model "Qwen/Qwen2.5-1.5B-Instruct" --max_length 256 --temperature 0
```

## Что важно знать

- `fine_tuning/train.py` поддерживает `--device auto|cpu|cuda`
- если выбрать `--device cpu`, 4-bit quantization автоматически отключается
- `inference/chat.py` использует chat template, если он есть у токенайзера модели
- если локальный кэш базовой модели неполный, чат автоматически подгрузит веса с Hugging Face
- для `Qwen2.5` нужна современная версия `transformers`; в проекте уже указано `transformers>=4.37.0`

## Что считать нормальным результатом

Для учебного проекта датасета размера `example_dataset.json` вполне достаточно, если цель:
- понять пайплайн LoRA
- увидеть, как модель меняет стиль ответов
- сравнить базовую и дообученную модель
- проверить обучение на своих примерах

Если цель именно “почти дословно запомнить ответы”, тогда обычно нужен больший датасет или более агрессивная настройка обучения.
