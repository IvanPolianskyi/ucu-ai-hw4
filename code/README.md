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
- Запити надсилаються до llama-server у тому самому середовищі. Код парсить число та скорочує дроби. Формат дробу та десятковий запис зберігаються окремо.

## Базова Gemma з повторним запитом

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

## Gemma з калькулятором

Спочатку створіть базові прогнози Gemma через compare.py і fallback.py, як описано вище. Запустіть один сервер із моделлю gemma-3-4b-it-Q4_K_M.gguf. У Colab використовувався GPU L4.

~~~sh
llama-server -m /path/to/gemma.gguf --alias gemma --port 8134 -ngl 99 -np 24 -c 36864
~~~

В іншому терміналі виконайте команди послідовно. Перший запуск створює банк прикладів із навчальної частини. Після першої оцінки повторні запити додаються в той самий журнал. Для чистого повторення почніть із порожньої теки runs/tools_v2.

~~~sh
python code/tools_math.py val
python code/merge_tools.py val
python code/tools_math.py test
python code/tools_math.py val --refine
python code/tools_math.py test --refine
python code/merge_tools.py val
python code/merge_tools.py test
python code/check_csv.py calculator
~~~

Перший варіант із голосуванням дає HW4_Gemma_Tools.csv. Для другого виконайте ще такі кроки.

~~~sh
python code/tools_math.py audit
python code/extra_math.py val
python code/merge_tools.py val --rank
python code/extra_math.py test
python code/merge_tools.py test --rank
python code/check_csv.py ranked
~~~

Результат другого варіанта збережеться в HW4_Gemma_Ranked.csv. Аудит перевіряє перший запит на навчальних задачах поза початковим банком. Їх можна використовувати для добору прикладів, тому цей показник не є незалежною оцінкою. Для рідкісних формулювань Gemma отримувала правильні відповіді лише на навчальних прикладах. Валідаційні й тестові запити містять тільки умову, інструкції та приклади з навчання.

У rank_math.py ранжуються готові відповіді Gemma. Для кожного виразу програма рахує, на скількох різних навчальних умовах зі схожим записом задачі модель правильно використала таку саму послідовність операцій і позицій чисел. Перевагу має більша підтримка, далі частота відповіді серед генерацій і попереднє голосування. За відсутності підтримки та більшості зберігається попередній вибір. Підстановка чисел у вирази з навчання не застосовується. Калькулятор виконує тільки вирази, згенеровані для поточної задачі.

Генерація обмежена 96 токенами. Спроби 0 і 1 жадібні, інші використовують температуру 0,45 та seed 42 плюс номер спроби. Результат може відрізнятися залежно від версії llama.cpp та порядку обробки паралельних запитів. Для раннього англомовного експерименту див. [версію 8e4ad1d](https://github.com/IvanPolianskyi/ucu-ai-hw4/tree/8e4ad1d/code).

Після виконання всіх експериментів команда `python code/by_skill.py` записує точність за навичками в runs/by_skill.csv і порівнює помилки двох адаптерів за ID. [Таблиця для 11 запусків](by_skill.csv) містить лише агреговані дані.
