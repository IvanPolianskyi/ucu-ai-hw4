# Запуск HW4

Потрібні Python 3.12, офіційний ZIP змагання і GPU. Розпакуйте train.csv, test.csv та sample_submission.csv у data/ в корені репозиторію. Команди нижче запускаються з кореня. Програма не надсилає дані чи прогнози до зовнішніх сервісів.

## Базові моделі

Завантажте llama-server із [llama.cpp](https://github.com/ggml-org/llama.cpp) з підтримкою вашого GPU та обидва файли Q4_K_M з [Gemma](https://huggingface.co/ggml-org/gemma-3-4b-it-GGUF) і [MamayLM](https://huggingface.co/INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0-GGUF). Передайте шляхи до завантажених файлів.

```sh
python code/compare.py --server /path/to/llama-server --gemma /path/to/gemma.gguf --mamay /path/to/mamay.gguf
```

Якщо встановлено кілька GPU, виведіть список через `llama-server --list-devices` та додайте `--device Vulkan1` або відповідну назву. Для кожної моделі виконуються direct, reason та few. Приклади добираються лише із тренувальної частини. Перемагає найбільша частка точних збігів на фіксованій валідації. Файл для Kaggle буде в runs/МОДЕЛЬ/СТРАТЕГІЯ/test/submission.csv. Команда відновлює завершені передбачення із generations.jsonl. Після зміни даних, моделі чи промптів використовуйте нову робочу копію.

## Донавчання

В окремому Python-середовищі з CUDA-версією PyTorch встановіть залежності. Звільніть GPU після інференсу.

```sh
python -m pip install -r code/requirements.txt
python code/lora.py train
python code/lora.py val
python code/summarize.py
```

Параметр `--base` приймає шлях до локальної копії офіційних ваг MamayLM. У runs/comparison.csv будуть результат базових моделей та результат адаптера для тих самих ID. Для подання адаптера запустіть `python code/lora.py test`. CSV збережеться у runs/mamay-lora/test/. Порівняння охоплює різні формати квантування (GGUF Q4_K_M та bitsandbytes NF4). Щоб відокремити ефект LoRA від зміни рушія, потрібен додатковий контроль із початковою моделлю в NF4.

## Артефакти для перевірки

- val/skills.csv містить кількість правильних відповідей і розмір вибірки для кожної навички.
- val/errors.csv містить умову, вихід моделі, прогноз та еталон. Категорії розрізняють відсутність числової відповіді, збіг із наведеним в умові типовим хибним результатом та інші помилки.
- runs/mamay-lora/adapter містить адаптер. Після оцінювання summarize.py додає картку моделі для Hugging Face.
- Усі числові відповіді генеруються локально. Код парсить число та скорочує дроби. Формат дробу та десятковий запис зберігаються окремо.
- Для власного звіту заповніть report.md згідно з офіційним README.md. Для публічного репозиторію включіть результати порівняння без розповсюдження сирих даних змагання.

## Фінальний варіант Gemma

Після compare.py запустіть сервер з тими самими вагами Gemma Q4_K_M в окремому терміналі.

```sh
llama-server -m /path/to/gemma.gguf --alias gemma --port 8134 -ngl 99 -np 8 -c 12288
```

З кореня проєкту виконайте наступні команди. Якщо compare.py вже обчислив тест для reason, run.py повторно використає журнал.

```sh
python code/run.py test gemma reason
python code/fallback.py val
python code/fallback.py test
```

Файл runs/gemma/reason-direct/test/submission.csv відповідає HW4_Gemma_final.csv. Повторний запит застосовується лише до відповідей, з яких не вдалося виділити число. Зупиніть сервер перед навчанням.

## Контроль із синтетичними даними

```sh
python code/lora.py train --synthetic
python code/lora.py val --synthetic
python code/summarize.py
```

Порівняйте runs/comparison.csv із [зафіксованими результатами](comparison.csv). Для перевірки вже навченого адаптера завантажте adapter_config.json та adapter_model.safetensors з [Hugging Face](https://huggingface.co/ivan1234eer/mamay-ucu-hw4-lora) у runs/mamay-lora/adapter/ і виконайте python code/lora.py val.
