"""Línea de comandos:  python -m tsmr <comando> [opciones]

    predict          Clasifica una o varias imágenes
    batch            Inferencia por lotes sobre carpetas/archivos (+ CSV opcional)
    stream           Simula inferencia en tiempo real a N cuadros por segundo
    evaluate         Métricas sobre una carpeta etiquetada (Derecha/, Izquierda/)
    benchmark        Mide latencia, rendimiento y memoria
    serve            Levanta la API REST + interfaz web
    prepare-dataset  Convierte el dataset YOLO a carpetas por clase
    train            Reproduce el entrenamiento del modelo final (configuración B)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

from .config import IMAGE_EXTENSIONS, REJECT_LABEL, Settings


# --------------------------------------------------------------- utilidades
def _expand_inputs(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            out += sorted(q for q in p.rglob("*") if q.is_file() and q.suffix.lower() in IMAGE_EXTENSIONS)
        elif p.is_file():
            out.append(p)
        else:
            raise FileNotFoundError(f"No existe '{raw}'.")
    if not out:
        raise ValueError("No se encontraron imágenes en las rutas indicadas.")
    return out


def _load_pipeline(args):
    from .pipeline import InferencePipeline
    t0 = time.perf_counter()
    pipe = InferencePipeline.from_checkpoint(
        args.model, device=args.device, min_confidence=args.min_confidence, threads=args.threads)
    return pipe, (time.perf_counter() - t0) * 1000.0


def _fmt(pred) -> str:
    if not pred.ok:
        return f"{pred.source}: ERROR - {pred.error}"
    t = pred.timings_ms
    probs = " ".join(f"P({k})={v:.3f}" for k, v in pred.probabilities.items())
    flag = "" if pred.accepted else "  [rechazada: confianza por debajo del umbral]"
    return (f"{pred.source}: {pred.decision} (confianza {pred.confidence:.3f}) | {probs} | "
            f"{t['total']:.1f} ms (pre {t['preprocess']:.1f}, inf {t['inference']:.1f}, post {t['postprocess']:.2f}){flag}")


def _write_json(path: str | Path, data) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False))


# ----------------------------------------------------------------- comandos
def cmd_predict(args) -> int:
    pipe, _ = _load_pipeline(args)
    files = _expand_inputs(args.images)
    failures = 0
    results = []
    for f in files:
        try:
            pred = pipe.predict(f)
        except Exception as exc:  # imagen ilegible: se informa y se continúa
            print(f"{f}: ERROR - {exc}", file=sys.stderr)
            failures += 1
            continue
        results.append(pred.to_dict())
        if not args.json:
            print(_fmt(pred))
    if args.json:
        print(json.dumps(results if len(results) != 1 else results[0], indent=2, ensure_ascii=False))
    return 1 if failures else 0


def cmd_batch(args) -> int:
    pipe, load_ms = _load_pipeline(args)
    files = _expand_inputs(args.inputs)
    preds, stats = pipe.predict_batch(files, batch_size=args.batch_size)
    decisions: dict[str, int] = {}
    for p in preds:
        if p.ok:
            decisions[p.decision] = decisions.get(p.decision, 0) + 1
    print(f"Imágenes: {stats.n_images} (ok {stats.n_ok}, con error {stats.n_errors}) | lote {stats.batch_size}")
    print(f"Tiempo total: {stats.total_ms:.0f} ms | {stats.throughput_img_s:.1f} img/s | "
          f"{stats.mean_ms_per_image:.1f} ms/imagen (carga del modelo: {load_ms:.0f} ms)")
    print("Decisiones:", ", ".join(f"{k}={v}" for k, v in sorted(decisions.items())) or "ninguna")
    for p in preds:
        if not p.ok:
            print(f"  ERROR {p.source}: {p.error}", file=sys.stderr)
    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["image", "decision", "label", "confidence", "p_Derecha", "p_Izquierda",
                        "accepted", "preprocess_ms", "inference_ms", "total_ms", "error"])
            for p in preds:
                if p.ok:
                    w.writerow([p.source, p.decision, p.label, f"{p.confidence:.6f}",
                                f"{p.probabilities['Derecha']:.6f}", f"{p.probabilities['Izquierda']:.6f}",
                                p.accepted, f"{p.timings_ms['preprocess']:.3f}",
                                f"{p.timings_ms['inference']:.3f}", f"{p.timings_ms['total']:.3f}", ""])
                else:
                    w.writerow([p.source, "", "", "", "", "", "", "", "", "", p.error])
        print(f"CSV guardado en {args.csv}")
    return 1 if stats.n_errors else 0


def cmd_stream(args) -> int:
    from .streaming import simulate_stream
    pipe, _ = _load_pipeline(args)
    files = _expand_inputs(args.inputs)
    pipe.warmup(2)

    def progress(i, pred, e2e):
        if args.verbose:
            print(f"cuadro {i:4d}: {pred.decision:<13} conf {pred.confidence:.3f} | latencia {e2e:.1f} ms")

    report, _ = simulate_stream(pipe, files, fps=args.fps, max_frames=args.max_frames,
                                realtime=not args.no_realtime, on_frame=progress)
    r = report
    print(f"Flujo simulado a {r.target_fps:g} fps ({'tiempo real' if r.realtime else 'sin pausas'}): "
          f"{r.frames_offered} cuadros ofrecidos, {r.frames_processed} procesados, {r.frames_dropped} descartados")
    print(f"Duración {r.duration_s:.2f} s | fps logrados {r.achieved_fps:.1f} | "
          f"cuadros que excedieron el periodo: {r.deadline_misses}")
    for name, d in (("procesamiento", r.processing_ms), ("extremo a extremo", r.end_to_end_ms)):
        print(f"Latencia {name} (ms): media {d['mean']:.1f} | p50 {d['p50']:.1f} | "
              f"p95 {d['p95']:.1f} | p99 {d['p99']:.1f} | máx {d['max']:.1f}")
    print("Decisiones:", ", ".join(f"{k}={v}" for k, v in sorted(r.decisions.items())))
    if args.json:
        _write_json(args.json, r.to_dict())
        print(f"JSON guardado en {args.json}")
    return 0


def cmd_evaluate(args) -> int:
    from .evaluation import evaluate_folder
    pipe, _ = _load_pipeline(args)
    res = evaluate_folder(pipe, args.root, batch_size=args.batch_size)
    m, classes = res["metrics"], res["metrics"]["classes"]
    print(f"Imágenes evaluadas: {m['n']} | errores: {m['errors']} | exactitud: {m['accuracy']:.4f} "
          f"(IC95 Wilson [{m['accuracy_ci95_wilson'][0]:.3f}, {m['accuracy_ci95_wilson'][1]:.3f}])")
    print("AUC (clase positiva %s): %s" % (m["positive_class"], f"{m['auc']:.4f}" if m["auc"] is not None else "n/d"))
    print("\nMatriz de confusión (filas = real, columnas = predicha):")
    print(" " * 12 + "".join(f"{c:>12}" for c in classes))
    for name, row in zip(classes, m["confusion_matrix"]):
        print(f"{name:<12}" + "".join(f"{v:>12d}" for v in row))
    print(f"\n{'clase':<12}{'precisión':>10}{'recall':>10}{'F1':>10}{'soporte':>10}")
    for name in classes:
        c = m["per_class"][name]
        print(f"{name:<12}{c['precision']:>10.4f}{c['recall']:>10.4f}{c['f1']:>10.4f}{c['support']:>10d}")
    bs = res["batch_stats"]
    print(f"\nRendimiento: {bs['throughput_img_s']:.1f} img/s ({bs['mean_ms_per_image']:.1f} ms/imagen)")
    wrong = [r for r in res["predictions"] if not r["correct"]]
    if wrong:
        print("\nImágenes mal clasificadas:")
        for r in wrong:
            print(f"  {r['image']}: real={r['true']} pred={r['pred']} conf={r['confidence']:.3f}")
    if args.out_dir:
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        _write_json(out / "metrics.json", {"metrics": m, "batch_stats": bs, "skipped": res["skipped"]})
        with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(res["predictions"][0].keys()))
            w.writeheader()
            w.writerows(res["predictions"])
        print(f"\nResultados guardados en {out}/ (metrics.json, predictions.csv)")
    return 0


def cmd_benchmark(args) -> int:
    from .benchmark import run_benchmark, to_markdown
    pipe, load_ms = _load_pipeline(args)
    sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    result = run_benchmark(pipe, image=args.image, iterations=args.iterations,
                           warmup=args.warmup, batch_sizes=sizes, model_load_ms=load_ms)
    md = to_markdown(result)
    print(md)
    if args.out:
        _write_json(args.out, result)
        print(f"\nJSON guardado en {args.out}")
    if args.markdown:
        Path(args.markdown).parent.mkdir(parents=True, exist_ok=True)
        Path(args.markdown).write_text(md + "\n", encoding="utf-8")
        print(f"Markdown guardado en {args.markdown}")
    return 0


def cmd_serve(args) -> int:
    import uvicorn
    os.environ["TSMR_MODEL_PATH"] = str(args.model)
    os.environ["TSMR_DEVICE"] = args.device
    os.environ["TSMR_MIN_CONFIDENCE"] = str(args.min_confidence)
    if args.threads:
        os.environ["TSMR_TORCH_THREADS"] = str(args.threads)
    uvicorn.run("tsmr.api:app", host=args.host, port=args.port, log_level="info")
    return 0


def cmd_prepare(args) -> int:
    from .dataset import prepare_dataset
    res = prepare_dataset(args.src, args.dst, overwrite=args.overwrite)
    print(f"Dataset listo en {res['output']} (descartadas: {res['discarded']})")
    for split, counts in res["counts"].items():
        print(f"  {split}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    return 0


def cmd_train(args) -> int:
    from .train import train_model_b
    log = train_model_b(args.dataset, args.out, epochs=args.epochs, batch_size=args.batch_size,
                        seed=args.seed, device=args.device)
    print(f"Modelo guardado en {args.out} ({log['images']} imágenes, {log['seconds']:.0f} s)")
    return 0


# ------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    s = Settings.from_env()
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default=str(s.model_path), help="Ruta de los pesos (.pt). Por omisión: %(default)s")
    common.add_argument("--device", default=s.device, help="cpu | cuda (por omisión: %(default)s)")
    common.add_argument("--min-confidence", type=float, default=s.min_confidence,
                        help="Rechaza predicciones con confianza menor (0 = no rechazar; no está calibrado)")
    common.add_argument("--threads", type=int, default=s.torch_threads, help="Hilos de PyTorch (0 = por omisión)")

    p = argparse.ArgumentParser(prog="python -m tsmr", description="Pipeline de inferencia ESP32-TSMR (Izquierda/Derecha).")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("predict", parents=[common], help="Clasifica imágenes")
    a.add_argument("images", nargs="+", help="Archivos o carpetas")
    a.add_argument("--json", action="store_true", help="Salida en JSON")
    a.set_defaults(func=cmd_predict)

    a = sub.add_parser("batch", parents=[common], help="Inferencia por lotes")
    a.add_argument("inputs", nargs="+", help="Archivos o carpetas (recursivo)")
    a.add_argument("--batch-size", type=int, default=16)
    a.add_argument("--csv", help="Guarda las predicciones en un CSV")
    a.set_defaults(func=cmd_batch)

    a = sub.add_parser("stream", parents=[common], help="Simula tiempo real")
    a.add_argument("inputs", nargs="+", help="Archivos o carpetas con los cuadros")
    a.add_argument("--fps", type=float, default=10.0, help="Cuadros por segundo a simular")
    a.add_argument("--max-frames", type=int, default=None, help="Total de cuadros (recicla las imágenes)")
    a.add_argument("--no-realtime", action="store_true", help="Sin pausas: mide capacidad máxima")
    a.add_argument("--json", help="Guarda el reporte en JSON")
    a.add_argument("-v", "--verbose", action="store_true", help="Una línea por cuadro")
    a.set_defaults(func=cmd_stream)

    a = sub.add_parser("evaluate", parents=[common], help="Métricas sobre carpeta etiquetada")
    a.add_argument("root", help="Carpeta con subcarpetas Derecha/ e Izquierda/ (p. ej. dataset/test)")
    a.add_argument("--batch-size", type=int, default=16)
    a.add_argument("--out-dir", help="Guarda metrics.json y predictions.csv")
    a.set_defaults(func=cmd_evaluate)

    a = sub.add_parser("benchmark", parents=[common], help="Mide rendimiento")
    a.add_argument("--image", help="Imagen real (por omisión: imagen sintética)")
    a.add_argument("--iterations", type=int, default=100)
    a.add_argument("--warmup", type=int, default=10)
    a.add_argument("--batch-sizes", default="1,4,8,16")
    a.add_argument("--out", help="Guarda el resultado en JSON")
    a.add_argument("--markdown", help="Guarda la tabla en Markdown")
    a.set_defaults(func=cmd_benchmark)

    a = sub.add_parser("serve", parents=[common], help="API REST + interfaz web")
    a.add_argument("--host", default="127.0.0.1")
    a.add_argument("--port", type=int, default=8000)
    a.set_defaults(func=cmd_serve)

    a = sub.add_parser("prepare-dataset", help="YOLO -> carpetas por clase")
    a.add_argument("src", help="Carpeta del dataset clonado (ESP32-TSMR)")
    a.add_argument("dst", help="Carpeta de salida (p. ej. dataset)")
    a.add_argument("--overwrite", action="store_true")
    a.set_defaults(func=cmd_prepare)

    a = sub.add_parser("train", help="Reproduce el entrenamiento del modelo B")
    a.add_argument("--dataset", default="dataset", help="Salida de prepare-dataset")
    a.add_argument("--out", default="models/modelo_final_B.pt")
    a.add_argument("--epochs", type=int, default=10)
    a.add_argument("--batch-size", type=int, default=32)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--device", default="cpu")
    a.set_defaults(func=cmd_train)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
