# mealie-import-handwritten

Python CLI (`recipe-import`) that turns photos of handwritten recipes into Mealie recipes using a
local vision model. This repository is **public**.

## Commands
- Setup: `python -m venv .venv`, then `.venv/Scripts/python -m pip install -e ".[dev]"`
- Check before committing: `ruff check . && ruff format --check . && pytest` (tools are in `.venv/Scripts`)
- Try it: `recipe-import doctor`, `recipe-import bench --match <name>`

## Rules
- Never commit photos, transcripts, real recipes, `.env` or tokens. Tests use generated images and
  invented text only. `RECIPE_WORKDIR` stays outside the repo.
- Recognition is local only. Do not add cloud OCR or cloud models.
- Never modify, move or delete the user's original photos.
- Never overwrite an existing Mealie recipe; the user may have edited it.
- Never print or log the Mealie token (`SecretStr`).
- Prefer flagging a doubtful reading over guessing. `T` (tablespoon) and `t` (teaspoon) differ, so
  never change the case of transcribed text.

## Layout (`src/mealie_import_handwritten/`)
- `config.py` settings; `cli.py` commands; `doctor.py` readiness checks
- `images.py` photo -> cleaned page images. Tries an open book first (`find_book_page`), then loose
  cards (`find_cards`), else keeps the whole photo. Cautious by design: a wrong crop loses text.
- `recognize.py` + `prompts/transcribe.txt` page image -> verbatim text through Ollama
- `bench.py` model comparison. Saved readings are keyed on photo, image size and prompt.

## Notes
- Transcription (vision) and recipe structuring (text) are separate stages, so structured fields can
  be checked against the transcript to catch invented content.
- Development PC has no GPU: a page takes minutes. Do not run two models at once.
