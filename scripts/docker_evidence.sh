#!/usr/bin/env bash
# Construye la imagen, la ejecuta con límites tipo "edge" y guarda evidencia en evidencia/<fecha>/.
# Requisitos: Docker, models/modelo_final_B.pt presente, curl, python3.
set -euo pipefail
cd "$(dirname "$0")/.."
CPUS="${CPUS:-1}"; MEM="${MEM:-512m}"; PORT="${PORT:-8000}"; NAME=tsmr-evidencia
OUT="evidencia/$(date +%Y%m%d_%H%M%S)"; mkdir -p "$OUT"
[ -f models/modelo_final_B.pt ] || { echo "Falta models/modelo_final_B.pt (ver models/README.md)"; exit 1; }
SAMPLE="$(find samples -type f -name '*.jpg' | head -1)"

{ docker version; docker info | head -20; } > "$OUT/docker_info.txt" 2>&1
docker build -t esp32-tsmr:1.0.0 . 2>&1 | tee "$OUT/build.log"
docker image ls esp32-tsmr:1.0.0 > "$OUT/image_size.txt"

docker rm -f $NAME >/dev/null 2>&1 || true
docker run -d --name $NAME --cpus "$CPUS" --memory "$MEM" -p "$PORT":8000 esp32-tsmr:1.0.0 >/dev/null
trap 'docker logs $NAME > "$OUT/container.log" 2>&1 || true; docker rm -f $NAME >/dev/null 2>&1 || true' EXIT

for i in $(seq 1 60); do
  curl -fs "localhost:$PORT/health" >/dev/null 2>&1 && break; sleep 1
done
curl -s "localhost:$PORT/health" | tee "$OUT/health.json"; echo
curl -s "localhost:$PORT/info" > "$OUT/info.json"
curl -s -F "file=@$SAMPLE" "localhost:$PORT/predict" | tee "$OUT/predict.json"; echo
python3 scripts/benchmark_api.py --url "http://localhost:$PORT" --image "$SAMPLE" -n 100 --out "$OUT/benchmark_api.json"
docker stats --no-stream $NAME | tee "$OUT/docker_stats.txt"
curl -s "localhost:$PORT/stats" > "$OUT/stats.json"
docker inspect --format '{{json .State.Health}}' $NAME > "$OUT/healthcheck.json" || true
echo "Evidencia guardada en $OUT (límites: --cpus $CPUS --memory $MEM)"
