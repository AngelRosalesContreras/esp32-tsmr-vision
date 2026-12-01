import pytest
from PIL import Image

from tsmr.dataset import prepare_dataset
from tsmr.evaluation import collect_labeled, evaluate_folder
from tsmr.streaming import simulate_stream


# ---- simulación de tiempo real
def test_stream_no_realtime_processes_everything(pipeline, image_files):
    rep, results = simulate_stream(pipeline, image_files, fps=10, max_frames=9, realtime=False)
    assert rep.frames_offered == rep.frames_processed == 9 and rep.frames_dropped == 0
    assert len(results) == 9 and sum(rep.decisions.values()) == 9


def test_stream_drops_frames_when_too_slow(pipeline, image_files):
    rep, _ = simulate_stream(pipeline, image_files, fps=5000, max_frames=40, realtime=True)
    assert rep.frames_dropped > 0
    assert rep.frames_processed + rep.frames_dropped == rep.frames_offered == 40
    assert rep.end_to_end_ms["max"] >= rep.processing_ms["max"] - 1e-6


def test_stream_keeps_up_when_slow_rate(pipeline, image_files):
    rep, _ = simulate_stream(pipeline, image_files, fps=4, max_frames=3, realtime=True)
    assert rep.frames_dropped == 0 and rep.frames_processed == 3 and rep.duration_s >= 0.45


@pytest.mark.parametrize("kwargs", [dict(fps=0), dict(fps=-1), dict(max_frames=0)])
def test_stream_invalid_args(pipeline, image_files, kwargs):
    with pytest.raises(ValueError):
        simulate_stream(pipeline, image_files, **{"fps": 5, **kwargs})


def test_stream_needs_sources(pipeline):
    with pytest.raises(ValueError):
        simulate_stream(pipeline, [])


# ---- evaluación de carpeta etiquetada
def _make_folder(root, n_per_class=3):
    for cls in ("Derecha", "Izquierda"):
        (root / cls).mkdir(parents=True)
        for i in range(n_per_class):
            Image.new("RGB", (40, 40), (i * 30, 50, 90)).save(root / cls / f"{i}.png")
    return root


def test_evaluate_folder(pipeline, tmp_path):
    root = _make_folder(tmp_path / "test")
    res = evaluate_folder(pipeline, root, batch_size=4)
    m = res["metrics"]
    assert m["n"] == 6 and sum(sum(r) for r in m["confusion_matrix"]) == 6
    assert len(res["predictions"]) == 6 and res["skipped"] == []
    assert {r["true"] for r in res["predictions"]} == {"Derecha", "Izquierda"}


def test_evaluate_rejects_unknown_class_folder(tmp_path):
    root = _make_folder(tmp_path / "t")
    (root / "Alto").mkdir()
    with pytest.raises(ValueError, match="Alto"):
        collect_labeled(root)


def test_evaluate_missing_or_empty(tmp_path):
    with pytest.raises(FileNotFoundError):
        collect_labeled(tmp_path / "nada")
    (tmp_path / "vacia").mkdir()
    with pytest.raises(ValueError):
        collect_labeled(tmp_path / "vacia")


# ---- conversión YOLO -> carpetas
def _yolo(src, split, stem, lines):
    (src / split / "images").mkdir(parents=True, exist_ok=True)
    (src / split / "labels").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32)).save(src / split / "images" / f"{stem}.jpg")
    (src / split / "labels" / f"{stem}.txt").write_text(lines)


def test_prepare_dataset(tmp_path):
    src = tmp_path / "src"
    _yolo(src, "train", "izq", "0 0.5 0.5 0.4 0.4\n")
    _yolo(src, "train", "der", "1 0.5 0.5 0.4 0.4\n")
    _yolo(src, "train", "alto", "2 0.5 0.5 0.4 0.4\n")          # clase descartada
    _yolo(src, "train", "mixta", "0 0.5 0.5 0.1 0.1\n1 0.2 0.2 0.1 0.1\n")  # dos clases
    _yolo(src, "train", "vacia", "")                              # sin etiqueta
    _yolo(src, "valid", "v1", "1 0.5 0.5 0.4 0.4\n")
    _yolo(src, "test", "t1", "0 0.5 0.5 0.4 0.4\n")
    res = prepare_dataset(src, tmp_path / "out")
    assert res["counts"] == {"train": {"Izquierda": 1, "Derecha": 1}, "val": {"Derecha": 1}, "test": {"Izquierda": 1}}
    assert res["discarded"] == 3
    assert (tmp_path / "out/val/Derecha/v1.jpg").is_file()
    with pytest.raises(FileExistsError):
        prepare_dataset(src, tmp_path / "out")
    prepare_dataset(src, tmp_path / "out", overwrite=True)


def test_prepare_dataset_missing_src(tmp_path):
    with pytest.raises(FileNotFoundError):
        prepare_dataset(tmp_path / "no", tmp_path / "out")
