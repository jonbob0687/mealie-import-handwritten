"""Command line interface."""

import sys
from typing import Annotated

import httpx
import ollama
import typer
from pydantic import ValidationError

from .bench import run_bench
from .config import Settings, check_local_model
from .doctor import run_checks
from .recognize import Recognizer

BENCH_MODELS = ["qwen3-vl:4b-instruct", "qwen3-vl:8b-instruct", "gemma4:e4b-it-qat"]

app = typer.Typer(
    help="Import photos of handwritten recipes into Mealie.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,  # locals could include the API token
)


@app.callback()
def main() -> None:
    # Recipe text can hold characters that a legacy Windows console encoding cannot print.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def load_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as error:
        typer.echo("Settings problem (see .env.example):", err=True)
        for item in error.errors():
            name = ".".join(str(part) for part in item["loc"]).upper()
            typer.echo(f"  {name}: {item['msg']}", err=True)
        raise typer.Exit(2) from None


@app.command()
def doctor() -> None:
    """Check settings, folders, Ollama and Mealie."""
    healthy = True
    for check in run_checks(load_settings()):
        typer.echo(f"[{'ok' if check.ok else 'FIX'}] {check.name}: {check.detail}")
        healthy = healthy and check.ok
    if not healthy:
        raise typer.Exit(1)


@app.command()
def bench(
    model: Annotated[
        list[str] | None, typer.Option(help="Model to test; repeat for several.")
    ] = None,
    max_edge: Annotated[
        int, typer.Option(min=400, help="Longest image side in pixels; smaller is faster.")
    ] = 1600,
    rerun: Annotated[bool, typer.Option(help="Ignore saved readings.")] = False,
    match: Annotated[str, typer.Option(help="Only photos whose name contains this.")] = "",
) -> None:
    """Compare models on your photos, scored against answer keys in RECIPE_WORKDIR/bench."""
    settings = load_settings()
    settings.create_folders()
    photos = [path for path in settings.photos() if match in path.name]
    if not photos:
        typer.echo(f"No matching photos in {settings.recipe_workdir}.", err=True)
        raise typer.Exit(1)
    models = model or BENCH_MODELS
    try:
        for name in models:
            check_local_model(name)
    except ValueError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(2) from None

    def percent(value: float | None) -> str:
        return "-" if value is None else f"{value:.0%}"

    failed = False
    for name in models:
        results = []
        try:
            for result in run_bench(
                photos,
                settings.bench,
                settings.work / "bench",
                [name],
                lambda m: Recognizer(settings.ollama_host, m).transcribe,
                max_edge,
                rerun,
            ):
                results.append(result)
                notes = [
                    note
                    for note, applies in (("saved", result.cached), ("CUT OFF", result.truncated))
                    if applies
                ]
                looking = "" if result.looking is None else f" ({result.looking:.0f}s looking)"
                wrong = "-" if result.wrong_numbers is None else result.wrong_numbers
                typer.echo(
                    f"{name}  {result.photo}  cards {result.cards}  {result.seconds:.0f}s{looking}"
                    f"  char errors {percent(result.char_error)}"
                    f"  word errors {percent(result.word_error)}"
                    f"  wrong numbers {wrong}" + (f"  ({', '.join(notes)})" if notes else "")
                )
        except (ollama.ResponseError, ConnectionError, httpx.HTTPError) as error:
            failed = True
            typer.echo(f"{name}: failed: {error}", err=True)
        if results:
            scored = [r.char_error for r in results if r.char_error is not None]
            average = percent(sum(scored) / len(scored)) if scored else "-"
            seconds = sum(r.seconds for r in results) / len(results)
            typer.echo(f"  = {name}: {seconds:.0f}s per photo, char errors {average}")
            typer.echo(f"    transcripts: {results[0].text_file.parent}\n")
    if failed:
        raise typer.Exit(1)
