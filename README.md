# mealie-import-handwritten

Import phone photos of handwritten recipes into a self-hosted [Mealie](https://mealie.io) server.
Handwriting is read by a vision model running on your own hardware through
[Ollama](https://ollama.com). Photos and recipes are never sent to a cloud service.

> **Status: early development.** Photo preparation, transcription and model comparison work.
> Turning transcripts into recipes and uploading them to Mealie are not built yet.

## What works today

- Reads JPEG, PNG, WebP and HEIC photos.
- Recipe notebooks: finds the page and crops off the slice of the facing page.
- Recipe cards: finds one or several cards in a photo, separates and straightens them.
- Softens shadows and removes GPS and other metadata from the working copies.
- Transcribes each page exactly as written, and compares models for speed and accuracy.

## Planned

Join recipes that run across pages, split pages that hold several recipes, expand abbreviations,
flag doubtful readings, and upload to Mealie tagged `needs-review` with the original photo attached.

## Requirements

- Python 3.11 or newer
- Ollama with a vision model. It runs without a GPU, but expect minutes per page. A computer with a
  GPU elsewhere on your network can do the work: set `OLLAMA_HOST` to its address.
- A Mealie server and an API token (needed once uploading is available)

## Setup

```sh
git clone https://github.com/jonbob0687/mealie-import-handwritten.git
cd mealie-import-handwritten
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux and macOS: source .venv/bin/activate
pip install -e .
cp .env.example .env            # then edit .env
ollama pull qwen3-vl:4b-instruct
recipe-import doctor
```

| Setting | Meaning |
|---|---|
| `RECIPE_WORKDIR` | Folder that holds your photos, outside any git repository. Working files go in its `work` subfolder. For Windows paths use forward slashes or single quotes, not double quotes |
| `MEALIE_URL` | Address of your Mealie server |
| `MEALIE_API_TOKEN` | Created in Mealie at `/user/profile/api-tokens` |
| `OLLAMA_HOST` | Address of Ollama; defaults to this computer |
| `OLLAMA_MODEL` | Vision model to use; cloud models are refused |

`.env` is ignored by git. Run commands from the folder that contains it.

## Taking photos

- Photograph every page, in order. For a notebook, fill the frame with one page at a time.
- Use a plain, darker background, even light, and hold the phone directly above the page.

## Comparing models

To score accuracy, put a text file with the correct transcription of a photo in
`RECIPE_WORKDIR/bench`, using the same name (`bench/pie.txt` for `pie.jpg`).

```sh
recipe-import bench                                      # default models
recipe-import bench --model qwen3-vl:4b-instruct --match pie
```

Readings are saved in `RECIPE_WORKDIR/work/bench`, so repeating the command only re-scores them.

## Development

```sh
pip install -e ".[dev]"
ruff check . && ruff format --check . && pytest
```

## License

MIT. See [LICENSE](LICENSE).
