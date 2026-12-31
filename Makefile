.PHONY: up down test bench demo calibrate logs
up:        ; docker compose up --build -d
down:      ; docker compose down
logs:      ; docker compose logs -f gateway
test:      ; pytest -q
bench:     ; python loadtest/loadtest.py batching
demo:      ; python loadtest/loadtest.py cache && python loadtest/loadtest.py breaker
calibrate: ; python loadtest/calibrate_threshold.py
