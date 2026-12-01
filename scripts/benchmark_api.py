#!/usr/bin/env python3
"""Mide latencia/rendimiento de la API HTTP (solo biblioteca estándar).

Uso: python scripts/benchmark_api.py --url http://localhost:8000 --image samples/Izquierda/<archivo>.jpg -n 100
"""
import argparse
import json
import statistics
import time
import urllib.request
import uuid


def multipart(field, filename, data):
    b = uuid.uuid4().hex
    head = (f'--{b}\r\nContent-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
            f"Content-Type: application/octet-stream\r\n\r\n").encode()
    return b, head + data + f"\r\n--{b}--\r\n".encode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--image", required=True)
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--out", help="guardar JSON")
    a = ap.parse_args()
    data = open(a.image, "rb").read()
    boundary, body = multipart("file", "bench.jpg", data)

    def once():
        r = urllib.request.Request(a.url + "/predict", data=body, method="POST",
                                   headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(r, timeout=30) as resp:
            resp.read()
        return (time.perf_counter() - t0) * 1000

    for _ in range(a.warmup):
        once()
    t_start = time.perf_counter()
    lat = sorted(once() for _ in range(a.n))
    wall = time.perf_counter() - t_start
    q = lambda p: lat[min(len(lat) - 1, int(round(p * (len(lat) - 1))))]
    res = {"requests": a.n, "mean_ms": statistics.fmean(lat), "p50_ms": q(.5), "p95_ms": q(.95),
           "max_ms": lat[-1], "throughput_req_s": a.n / wall}
    print(json.dumps(res, indent=2))
    if a.out:
        open(a.out, "w").write(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
