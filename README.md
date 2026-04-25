# HF Image Edit Pipeline

Пайплайн на **Python 3.10+** в духе production: выборка изображений из MS COCO (Hugging Face), описание через **BLIP-2**, генерация одной инструкции на редактирование через **Qwen2.5-Instruct**, редактирование изображений через **ComfyUI + Qwen-Image-Edit (API)**, объединение результатов в JSON с **относительными путями**, чтобы репозиторий оставался переносимым.

## Возможности

- Идемпотентные этапы: уже сделанная работа на диске пропускается, если не передан **`--force`** (где поддерживается).
- Пошаговая запись JSON для этапов анализа и промптов.
- Изоляция ошибок по изображению: при сбое на одном кадре остальные могут продолжить обрабатываться.
- Единый **`config.py`**: идентификаторы моделей, пути, промпты, гиперпараметры диффузии.

## Результаты и артефакты

- Подробное описание всех файлов в `results/`: см. **[`RESULTS.md`](RESULTS.md)**.
- Быстрый “кто что генерирует”:
  - `download_dataset` → `results/input_manifest.json` (+ `data/input/*.jpg`)
  - `analyze_images` → `results/image_analysis.json`
  - `generate_prompts` → `results/edit_prompts.json`
  - `edit_images_comfyui` → `data/edited/*.png`
  - `build_final_manifest` → `results/final_results.json`
  - `build_gallery_page` → `results/gallery.html`

## Структура проекта

```text
.
├── README.md
├── RESULTS.md
├── .env.example
├── .gitignore
├── .gitattributes
├── .python-version
├── pyproject.toml
├── requirements.txt
├── uv.lock
├── master_plan.txt          # подробное ТЗ (справочно)
├── src/
│   ├── config.py            # константы, пути, промпты, TypedDict
│   ├── utils.py             # I/O, seed, парсинг, логирование, изображения
│   ├── download_dataset.py  # HF-датасет → data/input + input_manifest.json
│   ├── analyze_images.py    # BLIP-2 → image_analysis.json
│   ├── generate_prompts.py  # Qwen → edit_prompts.json
│   ├── edit_images_comfyui.py  # ComfyUI API → data/edited/
│   ├── build_final_manifest.py  # слияние → final_results.json
│   ├── build_gallery_page.py   # final_results.json → results/gallery.html
│   ├── torch_device.py         # общая логика выбора torch device/dtype
│   └── run_pipeline.py         # оркестрация всех этапов
├── data/
│   ├── input/               # исходные JPEG (загрузчик)
│   └── edited/              # отредактированные PNG
├── results/                 # JSON-артефакты
├── workflows/               # ComfyUI workflow (API format)
└── index.html               # редирект на results/gallery.html (для GitHub Pages)
```

Все команды CLI запускайте **из корня репозитория**, чтобы корректно разрешался `config.PROJECT_ROOT`.

## Установка

Создайте виртуальное окружение и установите зависимости.

Важно: используйте **Python 3.10–3.12**. На Windows при загрузке больших моделей возможны нативные падения в `safetensors`; если видите `Windows fatal exception: access violation`, обновите `safetensors` до актуальной версии и перезапустите установку зависимостей.

```bash
python -m venv .venv
```

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
pip install -U pip
pip install -r requirements.txt
```

**Linux / macOS:**

```bash
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

### Установка через `uv` (рекомендуется)

Если используешь `uv`, то зависимости ставятся **воспроизводимо** из `uv.lock`.

1) Установи `uv` (один раз): см. `https://github.com/astral-sh/uv`
2) В корне проекта:

```bash
uv sync
```

После этого можно запускать команды без ручной активации venv:

```bash
uv run python -m src.run_pipeline --count 24 --seed 42
```

**Обновить lock** (когда меняешь зависимости в `pyproject.toml`):

```bash
uv lock
```

При первых запусках в кэш Hugging Face скачиваются **метаданные датасета**, веса **BLIP-2**, **Qwen** (в сумме несколько гигабайт). Для ComfyUI скачивание весов Qwen-Image-Edit происходит в папку ComfyUI.

## Запуск

### Весь пайплайн

```bash
python -m src.run_pipeline --count 24 --seed 42
```

Опция **`--force`** пробрасывается во все этапы, где она поддерживается (повторная загрузка, анализ, промпты, правка — по смыслу каждого скрипта).

По завершении пайплайна автоматически собирается HTML-страница `results/gallery.html` с 3 колонками: входное изображение / промпт / отредактированное изображение.

### По шагам

```bash
python -m src.download_dataset --count 24 --seed 42
python -m src.analyze_images
python -m src.generate_prompts
python -m src.edit_images_comfyui --server http://127.0.0.1:8000 --workflow workflows/comfyui_qwen_image_edit.api.json
python -m src.build_final_manifest
python -m src.build_gallery_page
```

## Галерея результатов (HTML)

После сборки `results/final_results.json` можно сгенерировать страницу `results/gallery.html` с 3 колонками:
входное изображение / промпт / отредактированное изображение.

```bash
python -m src.build_gallery_page
```

Открой `results/gallery.html` в браузере (файл использует относительные пути к `data/`).

### Публикация на GitHub (чтобы “до/после” отображалось как сайт)

В репозитории есть корневой `index.html`, который перенаправляет на `results/gallery.html`.
Включи **GitHub Pages** для репозитория: *Settings → Pages → Build and deployment → Deploy from a branch*,
выбери ветку (обычно `main`) и папку **`/(root)`**. После этого страница будет открываться как сайт и покажет картинки.

## ComfyUI (Windows) — автоматизация редактирования

Если `diffusers`-редактирование на Windows нестабильно (краши при загрузке safetensors, сетевые обрывы и т.п.), можно загрузить **Qwen-Image-Edit** в **ComfyUI** и прогнать все 24 изображения через HTTP API.

### Шаги

1) Запусти ComfyUI локально (в этом проекте ожидаем API на `http://127.0.0.1:8000`).
2) Собери рабочий workflow для Qwen-Image-Edit в UI.
3) Экспортируй workflow в JSON в **API формате** (ComfyUI → Workflow → Save (API Format)).
4) Сохрани файл как `workflows/comfyui_qwen_image_edit.json`.
5) Запусти батч:

```bash
python -m src.edit_images_comfyui --workflow workflows/comfyui_qwen_image_edit.api.json --force
```

### Флаги `edit_images_comfyui`

- **`--server`**: URL ComfyUI (по умолчанию `http://127.0.0.1:8000`).
- **`--workflow`**: путь к workflow JSON (API format), который будет отправляться в `/prompt`.
- **`--force`**: перегенерировать, даже если `data/edited/edit_<image_id>.png` уже существует.
- **`--ids`**: обработать только указанные `image_id` (через запятую), напр. `--ids img_0008,img_0012`. Пусто = все.
- **`--limit`**: ограничить число обрабатываемых изображений после фильтров. `0` = без лимита.

| Скрипт | Основные флаги |
|--------|-----------------|
| `download_dataset` | `--count`, `--seed`, `--force` |
| `analyze_images` | `--force` |
| `generate_prompts` | `--force` |
| `edit_images_comfyui` | `--server`, `--workflow`, `--force`, `--ids`, `--limit` |
| `build_final_manifest` | `--force` (информационный лог при перезаписи) |

## Форматы JSON

Все пути внутри JSON **относительно корня проекта** и с **прямыми слэшами** (`/`).

### Какой скрипт что формирует

- `python -m src.download_dataset` → `results/input_manifest.json` + файлы `data/input/img_XXXX.jpg`
- `python -m src.analyze_images` → `results/image_analysis.json`
- `python -m src.generate_prompts` → `results/edit_prompts.json`
- `python -m src.edit_images_comfyui` → файлы `data/edited/edit_img_XXXX.png` (JSON не пишет)
- `python -m src.build_final_manifest` → `results/final_results.json`
- `python -m src.build_gallery_page` → `results/gallery.html` (HTML, не JSON)
- `python -m src.run_pipeline` → запускает все шаги по порядку и собирает те же артефакты

### `results/input_manifest.json`

Одна запись на каждое загруженное изображение.

| Поле | Описание |
|------|----------|
| `image_id` | Стабильный идентификатор, напр. `img_0001` |
| `dataset_name` | Идентификатор датасета на HF |
| `dataset_index` | Индекс строки в объединённой таблице train+validation, использованной для выборки |
| `original_file_name` | Базовое имя файла в COCO |
| `local_path` | Относительный путь к сохранённому JPEG, напр. `data/input/img_0001.jpg` |

### `results/image_analysis.json`

| Поле | Описание |
|------|----------|
| `image_id`, `file_name`, `source_path` | Идентификация и относительный путь к исходному изображению |
| `caption` | Краткое описание (после парсинга) |
| `objects` | Список объектов (нормализованный) |
| `raw_response` | Сырой текст ответа модели |

### `results/edit_prompts.json`

| Поле | Описание |
|------|----------|
| `edit_type` | Один из: `background_change`, `weather_atmosphere`, `color_style`, `simple_object_addition` |
| `edit_prompt` | Короткая английская инструкция для редактирования (используется в ComfyUI workflow) |
| `raw_response` | Сырой вывод модели (строки `EditType:` / `Prompt:`) |

### `results/final_results.json`

Слияние манифеста, анализа и промптов по `image_id`, затем проверка отредактированного файла на диске.

| Поле | Описание |
|------|----------|
| `source_image` | Относительный путь к входному JPEG |
| `edited_image` | Относительный путь к `data/edited/edit_<image_id>.png`, либо `null`, если файла нет |
| `status` | `"success"`, если отредактированный файл существует, иначе `"failed"` |

## GPU и память

- Для BLIP-2 и Qwen **желательна CUDA**. При отсутствии CUDA скрипты пишут предупреждение и переходят на **CPU** (`float32`); время работы сильно растёт.
- **VRAM:** практично запускать тяжёлые этапы отдельными процессами (`analyze_images` → `generate_prompts` → `edit_images_comfyui`), чтобы ОС освобождала память GPU между запусками.
- **ComfyUI/Qwen-Image-Edit:** параметры качества (steps/CFG/LoRA) настраиваются в ComfyUI workflow.
- **Кэш HF:** при маленьком системном диске задайте `HF_HOME` или `TRANSFORMERS_CACHE` на быстрый том.

## Известные ограничения

- **Первые загрузки** с Hugging Face Hub могут быть долгими или обрываться на нестабильной сети; повтор — вручную, перезапуском этапа.
- **Windows: длинные пути / антивирус** иногда мешают записи или распаковке Hub; при странных I/O-ошибках добавьте проект или папку кэша в исключения.
- **Картинки COCO через `coco_url`:** если в parquet нет встроенных пикселей, `download_dataset` уходит в HTTP-загрузку; в корпоративной сети может понадобиться настройка прокси.
- Для многих токенизаторов (в т.ч. Qwen) нужен **`sentencepiece`**; без него `transformers` падает с ошибкой импорта.
- **`results/*.json`** по умолчанию **не** игнорируются в `.gitignore`, чтобы можно было коммитить небольшие манифесты; если JSON коммитить не нужно — раскомментируйте соответствующую строку в **`.gitignore`**.

## Безопасность

- **Не коммитьте `.env`**. Используйте `.env.example` как шаблон.
- Если токен Hugging Face когда-либо попадал в историю репозитория, **срочно отзовите/перевыпустите** его в настройках аккаунта HF.
