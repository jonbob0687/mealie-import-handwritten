# mealie-import-handwritten

Import phone photos of handwritten recipes into a self-hosted [Mealie](https://mealie.io) server.
Handwriting is read by a vision model running on your own hardware through
[Ollama](https://ollama.com). Photos and recipes are never sent to a cloud service.

> **Status: early development.** Works end to end, but has been tried on only one notebook: 85 photos,
> 111 recipes. Most pages had at least one misread word or amount, so always compare the result with
> the photo.

## What it does

1. **Prepares** each photo (JPEG, PNG, WebP or HEIC): turns it upright, softens shadows, and crops to
   the page. In an open book it cuts off the slice of the facing page. Several recipe cards in one
   photo are separated.
2. **Reads** each page word for word with the vision model.
3. **Splits and joins:** a page can hold several recipes, and a recipe can run over several pages.
4. **Sorts** the words into ingredients, steps, times and servings, then checks that no words were
   added or lost.
5. **Uploads** to Mealie, tagged `handwritten` and `needs-review`, with the page as the cover, the
   photos attached (without GPS or other metadata), and the original transcription in a note.

### Review every recipe

Models misread handwriting without noticing. The most common mistake so far is a whole number in front
of a fraction: `1 1/2` read as `1/2`. In a two-column ingredient list, a column can be missing. **Check every amount against the attached photo before you remove
the `needs-review` tag.** The tool does not guess on your behalf:

- A lone `T` or `t` (tablespoon or teaspoon) stays as written and is listed under "Please check".
- Ranges, unreadable amounts and units your Mealie does not know stay as plain text.
- Foods are matched to those already in Mealie, and new ones are never created. Without a clear match
  the name stays in the note. If you often see that, add the name as an alias of the right food.
- Existing recipes in Mealie are never changed. The tool does not look for duplicates either: a recipe
  you already have is added again, and Mealie puts "(1)" after its name.

## Requirements

- Python 3.11 or newer
- Ollama with a vision model. It runs without a GPU, but expect minutes per page. A computer with a
  GPU elsewhere on your network can do the work: set `OLLAMA_HOST` to its address.
- A Mealie server and an API token from a user who may organize recipes (to create the tags)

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

## Use

Put photos in `RECIPE_WORKDIR`, then:

```sh
recipe-import run --dry-run    # read everything, write previews to work/preview, upload nothing
recipe-import run --limit 1    # upload one recipe to see how it looks
recipe-import run              # upload the rest
recipe-import run --watch      # keep running and pick up new photos
recipe-import status           # what has been uploaded
```

Finished work is saved, so you can stop and run again at any time. To upload a recipe again, delete it
in Mealie and use `recipe-import run --redo "part of the title"`.

## Taking photos

- Photograph every page, in order: photos are read in file name order, and a page without a recipe
  name continues the recipe before it. Use subfolders to keep collections apart.
- For a notebook, fill the frame with one page at a time.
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
