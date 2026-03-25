# Запуск модели для общения

Эта папка содержит код для запуска модели в терминале после обучения LoRA.

## Рекомендуемое использование

Базовая модель для проекта:

- `Qwen/Qwen2.5-1.5B-Instruct`

Пример запуска с дообученной LoRA-моделью:

```powershell
python .\inference\chat.py --base_model "Qwen/Qwen2.5-1.5B-Instruct" --lora_model ".\fine_tuning\qwen25_15b_lora" --max_length 256
```

Пример запуска только базовой модели:

```powershell
python .\inference\chat.py --base_model "Qwen/Qwen2.5-1.5B-Instruct" --max_length 256
```

## Проверка LoRA без случайности

Чтобы честно сравнить ответы базовой и дообученной модели, лучше убрать sampling:

```powershell
python .\inference\chat.py --base_model "Qwen/Qwen2.5-1.5B-Instruct" --lora_model ".\fine_tuning\qwen25_15b_lora" --max_length 256 --temperature 0
```

И отдельно без LoRA:

```powershell
python .\inference\chat.py --base_model "Qwen/Qwen2.5-1.5B-Instruct" --max_length 256 --temperature 0
```

## Параметры

- `--base_model` - имя базовой модели с Hugging Face
- `--lora_model` - путь к папке с LoRA-весами
- `--system_prompt` - системный промпт
- `--max_length` - максимальное число новых токенов в ответе
- `--temperature` - температура генерации

## Команды в чате

- `quit`, `exit`, `q` - выход
- `clear` - очистка истории

## Что важно знать

- если у токенайзера есть chat template, он будет использован автоматически
- если локальный кэш базовой модели неполный, скрипт догрузит веса с Hugging Face
- при `--temperature 0` генерация становится детерминированной и удобной для сравнения
- LoRA на маленьком учебном датасете обычно влияет на стиль и формулировки, а не гарантирует дословное совпадение с примерами
