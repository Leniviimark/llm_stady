# Артефакты результатов (`results/`)

Проект пишет промежуточные и финальные артефакты в папку `results/`. Большинство из них — JSON, которые получаются по шагам и могут быть пересобраны.

## Обзор: файл → каким скриптом создан → из чего

- **`results/input_manifest.json`**
  - **Создаёт**: `python -m src.download_dataset`
  - **Входы**: датасет Hugging Face `phiyodr/coco2017`, аргументы `--count`, `--seed`
  - **Также пишет**: файлы `data/input/img_XXXX.jpg`

- **`results/image_analysis.json`**
  - **Создаёт**: `python -m src.analyze_images`
  - **Входы**: `results/input_manifest.json` + файлы из `data/input/`
  - **Модель**: `Salesforce/blip2-opt-2.7b`

- **`results/edit_prompts.json`**
  - **Создаёт**: `python -m src.generate_prompts`
  - **Входы**: `results/image_analysis.json`
  - **Модель**: `Qwen/Qwen2.5-1.5B-Instruct`

- **`results/final_results.json`**
  - **Создаёт**: `python -m src.build_final_manifest`
  - **Входы**: `results/input_manifest.json` + `results/image_analysis.json` + `results/edit_prompts.json` + наличие файлов в `data/edited/`
  - **Смысл**: один объединённый объект на каждый `image_id`; поле `edited_image` становится `null`, если итогового PNG нет на диске.

- **`results/gallery.html`**
  - **Создаёт**: `python -m src.build_gallery_page`
  - **Входы**: `results/final_results.json` + картинки в `data/input/` и `data/edited/`
  - **Смысл**: статическая HTML‑галерея “вход / промпт / результат”.

## Как пересобрать (чистый прогон)

Из корня репозитория:

```bash
python -m src.download_dataset --count 24 --seed 42 --force
python -m src.analyze_images --force
python -m src.generate_prompts --force
python -m src.edit_images_comfyui --workflow workflows/comfyui_qwen_image_edit.api.json --force
python -m src.build_final_manifest --force
python -m src.build_gallery_page
```

Или прогнать всё одной командой:

```bash
python -m src.run_pipeline --count 24 --seed 42 --force
```

## Что внутри JSON (форматы)

Все пути внутри JSON **относительно корня репозитория** и с **прямыми слэшами** (`/`).

### `results/input_manifest.json`

Одна запись на каждое загруженное входное изображение.

- `image_id`: стабильный идентификатор, напр. `img_0001`
- `dataset_name`: идентификатор датасета на HF
- `dataset_index`: индекс строки в объединённой таблице train+validation, использованной для выборки
- `original_file_name`: исходное имя файла в COCO
- `local_path`: `data/input/img_XXXX.jpg`

### `results/image_analysis.json`

Одна запись на каждое изображение после анализа BLIP‑2.

- `image_id`, `file_name`, `source_path`: идентификация и относительный путь к входному изображению
- `caption`: нормализованное описание
- `objects`: нормализованный список объектов (теги‑существительные)
- `raw_response`: сырой вывод модели (для отладки)

### `results/edit_prompts.json`

Одна запись на изображение с инструкцией на редактирование (из Qwen).

- `edit_type`: одно из `background_change`, `weather_atmosphere`, `color_style`, `simple_object_addition`
- `edit_prompt`: короткая английская инструкция для редактирования
- `raw_response`: сырой вывод модели (для отладки)

### `results/final_results.json`

Объединение результатов всех шагов + проверка наличия итогового PNG на диске.

- `source_image`: путь к входному изображению
- `edited_image`: `data/edited/edit_img_XXXX.png` или `null`
- `status`: `"success"`, если файл существует, иначе `"failed"`

