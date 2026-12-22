import pytest
from PIL import Image

from mealie_import_handwritten.bench import error_rates, number_errors, run_bench
from mealie_import_handwritten.recognize import Transcript


def test_error_rates():
    assert error_rates("1 c sugar\n", "1  c sugar") == (0, 0)
    chars, words = error_rates("1 T salt", "1 t salt")
    assert chars == pytest.approx(1 / 8)
    assert words == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        error_rates("  ", "x")


def test_number_errors():
    assert number_errors("1 1/2 c, bake 45-55 min at 325°F", "1½ c, bake 45-55 min at 325°F") == 0
    assert error_rates("1 1/2 c", "1½ c") == (0, 0)
    assert number_errors("1 2/3 cups", "1 ½ cups") == 1
    assert number_errors("2 eggs, 1 c milk", "2 eggs, c milk") == 1


def test_readings_are_saved_and_rescored(tmp_path):
    samples, out = tmp_path / "samples", tmp_path / "out"
    samples.mkdir()
    photo = samples / "pie.jpg"
    Image.new("RGB", (60, 40), "white").save(photo)
    calls = []

    def transcriber(model):
        def transcribe(image):
            calls.append(model)
            return Transcript("1 c sugar", 2.0, 1.5, False)

        return transcribe

    def run(**options):
        return list(run_bench([photo], samples, out, ["m:1", "m:2"], transcriber, **options))

    first = run()
    assert [r.model for r in first] == ["m:1", "m:2"]
    assert first[0].looking == 1.5
    assert first[0].char_error is None and not first[0].cached
    assert first[0].text_file.read_text("utf-8") == "1 c sugar"

    (samples / "pie.txt").write_text("1 c sugar", "utf-8")
    again = run()
    assert again[0].cached and again[0].char_error == 0
    assert len(calls) == 2

    run(rerun=True)
    assert len(calls) == 4
    run(max_edge=500)
    assert len(calls) == 6
