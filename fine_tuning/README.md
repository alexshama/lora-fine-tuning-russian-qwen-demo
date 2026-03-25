# Fine-tuning модели с LoRA

`train.py` дообучает LoRA-адаптер поверх базовой модели Hugging Face.

## Что поддерживается

- устройство: `--device auto|cpu|cuda`
- датасеты: `.json` и `.jsonl`
- форматы примеров:
  - `text`
  - `instruction/output`
  - `prompt/completion`
  - `input/output`

Для instruct-моделей проект автоматически приводит данные к chat-формату.

## Рекомендуемая модель

Основной вариант для проекта:

- `Qwen/Qwen2.5-1.5B-Instruct`

Более лёгкий вариант:

- `Qwen/Qwen2.5-0.5B-Instruct`

## Быстрый запуск

### GPU

```powershell
python .\fine_tuning\train.py --model_name "Qwen/Qwen2.5-1.5B-Instruct" --dataset_path ".\example_dataset.json" --output_dir ".\fine_tuning\qwen25_15b_lora" --use_4bit --num_train_epochs 3 --per_device_train_batch_size 1 --gradient_accumulation_steps 4 --device cuda
```

### CPU

```powershell
python .\fine_tuning\train.py --model_name "Qwen/Qwen2.5-0.5B-Instruct" --dataset_path ".\example_dataset.json" --output_dir ".\fine_tuning\qwen25_05b_lora_cpu" --num_train_epochs 1 --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --device cpu
```

### Smoke-test

```powershell
python .\fine_tuning\train.py --model_name "sshleifer/tiny-gpt2" --dataset_path ".\example_dataset.json" --output_dir ".\fine_tuning\tmp_cpu_test" --num_train_epochs 1 --per_device_train_batch_size 1 --gradient_accumulation_steps 1 --max_length 32 --device cpu
```

## Полезные параметры

- `--model_name` - базовая модель с Hugging Face
- `--dataset_path` - путь к `.json` или `.jsonl`
- `--output_dir` - папка для сохранения LoRA-весов
- `--num_train_epochs` - число эпох
- `--per_device_train_batch_size` - размер батча
- `--gradient_accumulation_steps` - накопление градиента
- `--max_length` - максимальная длина токенизированного примера
- `--use_4bit` - квантование, только для GPU
- `--device` - `auto`, `cpu` или `cuda`

## Практические рекомендации

- для GPU с 8 GB VRAM начинайте с `--per_device_train_batch_size 1`
- для экономии памяти на GPU используйте `--use_4bit`
- на CPU не используйте `--use_4bit`
- для технической проверки пайплайна используйте `sshleifer/tiny-gpt2`

## Про учебный датасет

Файл `example_dataset.json` подходит для учебного проекта:

- чтобы понять весь пайплайн LoRA
- чтобы увидеть разницу между базовой и дообученной моделью
- чтобы проверить свои данные на небольшом наборе примеров

Но на таком размере датасета модель не обязана дословно повторять ответы. Обычно меняется:

- стиль ответа
- структура объяснения
- близость формулировок к примерам
