import pytest
import torch

from tsmr.config import CLASSES, REJECT_LABEL
from tsmr.model import build_model, load_model
from tsmr.pipeline import InferencePipeline


def test_predict_fields_and_probabilities(pipeline, png_bytes):
    p = pipeline.predict(png_bytes, name="x.png")
    assert p.ok and p.source == "x.png" and p.image_size == (96, 64)
    assert set(p.probabilities) == set(CLASSES)
    assert sum(p.probabilities.values()) == pytest.approx(1.0, abs=1e-5)
    assert p.label == max(p.probabilities, key=p.probabilities.get)
    assert p.confidence == pytest.approx(p.probabilities[p.label])
    assert p.confidence >= 0.5 and p.accepted and p.decision == p.label
    assert set(p.timings_ms) == {"preprocess", "inference", "postprocess", "total"}
    assert p.timings_ms["total"] >= p.timings_ms["inference"]


def test_deterministic(pipeline, png_bytes):
    a, b = pipeline.predict(png_bytes), pipeline.predict(png_bytes)
    assert a.probabilities == b.probabilities


def test_rejection_threshold(pipeline, png_bytes):
    strict = InferencePipeline(pipeline.model, min_confidence=1.0)
    p = strict.predict(png_bytes)
    assert p.accepted is False and p.decision == REJECT_LABEL and p.label in CLASSES
    relaxed = InferencePipeline(pipeline.model, min_confidence=0.5)  # con 2 clases nunca rechaza
    assert relaxed.predict(png_bytes).accepted is True


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_invalid_min_confidence(pipeline, bad):
    with pytest.raises(ValueError):
        InferencePipeline(pipeline.model, min_confidence=bad)


def test_batch_matches_single_and_keeps_order(pipeline, image_files):
    singles = [pipeline.predict(f) for f in image_files]
    preds, stats = pipeline.predict_batch(image_files, batch_size=3)
    assert [p.source for p in preds] == [str(f) for f in image_files]
    for s, b in zip(singles, preds):
        for c in CLASSES:
            assert b.probabilities[c] == pytest.approx(s.probabilities[c], abs=1e-4)
    assert stats.n_images == 4 and stats.n_ok == 4 and stats.n_errors == 0 and stats.throughput_img_s > 0


def test_batch_survives_bad_items(pipeline, png_bytes):
    sources = [png_bytes, b"basura", png_bytes, b""]
    preds, stats = pipeline.predict_batch(sources, batch_size=2, names=["a", "b", "c", "d"])
    assert [p.ok for p in preds] == [True, False, True, False]
    assert [p.source for p in preds] == ["a", "b", "c", "d"]
    assert preds[1].error and stats.n_ok == 2 and stats.n_errors == 2


def test_batch_all_bad_and_invalid_size(pipeline):
    preds, stats = pipeline.predict_batch([b"x", b"y"])
    assert stats.n_ok == 0 and all(not p.ok for p in preds)
    with pytest.raises(ValueError):
        pipeline.predict_batch([b"x"], batch_size=0)


def test_info(pipeline):
    info = pipeline.info()
    assert info["classes"] == list(CLASSES) and info["parameters"] > 1_000_000 and info["input_size"] == [224, 224]


# ---- carga de pesos
def test_load_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="modelo_final_B.pt"):
        load_model(tmp_path / "no.pt")


def test_load_wrong_head_size(tmp_path):
    path = tmp_path / "w3.pt"
    torch.save(build_model(3).state_dict(), path)
    with pytest.raises(ValueError, match="no corresponden"):
        load_model(path)


def test_load_wrapped_and_dataparallel_checkpoints(tmp_path):
    sd = build_model().state_dict()
    wrapped = tmp_path / "wrapped.pt"
    torch.save({"state_dict": sd, "epoch": 3}, wrapped)
    prefixed = tmp_path / "prefixed.pt"
    torch.save({f"module.{k}": v for k, v in sd.items()}, prefixed)
    for path in (wrapped, prefixed):
        m = load_model(path)
        assert not m.training and all(not p.requires_grad for p in m.parameters())


def test_load_rejects_non_state_dict(tmp_path):
    path = tmp_path / "bad.pt"
    torch.save([1, 2, 3], path)
    with pytest.raises(ValueError):
        load_model(path)
