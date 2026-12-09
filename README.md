# Vacancy NET: извлечение требований из вакансий аналитиков и DS/ML

Сервис находит в тексте вакансии сущности трех типов: `skill` (инструменты и технологии), `conditionals` (условия работы и льготы) и `experience` (требования к опыту).  
Модель: дообученный трансформер **GLiNER** (`urchade/gliner_multi-v2.1` на базе `mDeBERTa-v3`).  
Веб-сайт ищет вакансии по выбранным навыкам, опыту и условиям (из предсобранной базы SQLite) и подсвечивает найденные сущности в тексте, а также позволяет проверить модель на любом новом тексте.

## Быстрый старт (если модель `models/ft100` и база уже есть)

Все команды выполняются **из корня проекта** 

### macOS (Apple Silicon / Intel)
```bash
git clone https://github.com/kuliginavarvara/Vacancy_NET && cd vacancy-ner
conda create -n <название окружения> python=3.11 -y && conda activate <название окружения>
pip install -r requirements.txt

# Запуск сайта и API:
MODEL_PATH=models/ft100 uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### Windows (PowerShell)
```powershell
conda create -n <название окружения> python=3.11 -y
conda activate <название окружения>
pip install -r requirements.txt

# Запуск сайта и API:
$env:MODEL_PATH="models/ft100"
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

После запуска откройте в браузере:
* **Сайт:** http://127.0.0.1:8000/
* **Swagger-документация API:** http://127.0.0.1:8000/docs

*(Режим заглушки без обученной модели: `USE_STUB=1 uvicorn backend.main:app` на macOS или `$env:USE_STUB="1"; uvicorn backend.main:app` в PowerShell).*

## Запуск с нуля

```bash
git clone https://github.com/kuliginavarvara/Vacancy_NET && cd vacancy-ner
conda create -n vacancy-ner python=3.11 -y && conda activate vacancy-ner    # или python -m venv .venv
pip install -r requirements.txt
```
### 1. Данные
```bash
python -m nlp.prepare_data --data data/labelstudio_all.json
```
Создается `data/splits.json` (`train`: 113, `dev`: 32, `test`: 34 вакансии; почти-дубликаты попадают в одну часть).

### 2. Вариант А: Запуск на своем компьютере (macOS / Windows)

```bash
# Базовые решения на dev:
python -m nlp.evaluate --model rules --name rules --split dev
python -m nlp.evaluate --model urchade/gliner_multi-v2.1 --name zero_shot --split dev
python -m nlp.evaluate --model urchade/gliner_multi-v2.1 --name zero_shot_prompts --split dev --threshold 0.3 \
  --prompts "skill=программа, библиотека или технология;conditionals=льгота или условие работы;experience=требуемый опыт работы"

# Дообучение основной модели (100% train, 10 эпох):
# На macOS M-серии используйте --device cpu (на MPS GLiNER работает медленнее из-за свопа).
# На Windows с видеокартой NVIDIA используйте --device cuda (или --device auto).
python -m nlp.train --data data/labelstudio_all.json --out models/ft100 --epochs 10 --device auto

# Оценка и подбор порога на dev:
python -m nlp.evaluate --model models/ft100 --name ft100 --split dev --frac 1.0
python -m nlp.evaluate --model models/ft100 --name ft100_t03 --split dev --frac 1.0 --threshold 0.3
python -m nlp.evaluate --model models/ft100 --name ft100_t07 --split dev --frac 1.0 --threshold 0.7

# Кривая обучения (25% и 50% данных):
python -m nlp.train --data data/labelstudio_all.json --out models/ft25 --epochs 10 --frac 0.25 --device auto
python -m nlp.evaluate --model models/ft25 --name ft25 --split dev --frac 0.25
python -m nlp.train --data data/labelstudio_all.json --out models/ft50 --epochs 10 --frac 0.5 --device auto
python -m nlp.evaluate --model models/ft50 --name ft50 --split dev --frac 0.5

# Финальная проверка на test (один раз):
python -m nlp.evaluate --model rules --name rules_FINAL --split test
python -m nlp.evaluate --model urchade/gliner_multi-v2.1 --name zero_shot_FINAL --split test
python -m nlp.evaluate --model models/ft100 --name ft100_FINAL --split test --frac 1.0
```

### 3. Вариант Б: Обучение в Google Colab (GPU T4)
Откройте `colab.research.google.com` - Среда выполнения - Сменить тип среды - T4 GPU:
```python
!pip install -q gliner==0.2.16 transformers==4.46.3
from google.colab import drive
drive.mount('/content/drive')

!git clone https://github.com/kuliginavarvara/Vacancy_NET.git
%cd Vacancy-NER

# Склейка и разделение (если splits.json еще не создан):
!python -m nlp.prepare_data --data data/labelstudio_all.json

# Обучение и оценка на GPU:
!python -m nlp.train --data data/labelstudio_all.json --out /content/drive/MyDrive/vacancy-ner/ft100 --epochs 10 --device cuda
!python -m nlp.evaluate --model /content/drive/MyDrive/vacancy-ner/ft100 --name ft100 --split dev --frac 1.0
!python -m nlp.evaluate --model /content/drive/MyDrive/vacancy-ner/ft100 --name ft100_FINAL --split test --frac 1.0

# Быстрая сборка базы вакансий на GPU и сохранение результатов на Google Диск:
!MODEL_PATH=/content/drive/MyDrive/vacancy-ner/ft100 python -m backend.build_db --input data/db_final.json
!cp data/vacancies.db /content/drive/MyDrive/vacancy-ner/
!cp -r results /content/drive/MyDrive/vacancy-ner/
```

## Тесты и диагностика

```bash
# Автотесты бэкенда (25 тестов: постобработка, БД, API, mock-предсказание):
python -m pytest backend/tests -q

# Проверка нестандартного ввода через настоящее API:
MODEL_PATH=models/ft100 python -m nlp.stress_test          # macOS
# В Windows PowerShell: $env:MODEL_PATH="models/ft100"; python -m nlp.stress_test

# Размер модели, пик памяти и скорость на 1 вакансию (model card):
python -m nlp.model_stats --model models/ft100
```
