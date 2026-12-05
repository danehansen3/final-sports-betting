.PHONY: db-up db-down migrate seed test lint daily snapshot status launchd-install launchd-uninstall

db-up:
	docker compose up -d --wait postgres

db-down:
	docker compose down

migrate:
	uv run alembic upgrade head

seed:
	uv run sb seed

test:
	uv run pytest -q

lint:
	uv run ruff check sports_betting tests

daily:
	uv run sb daily

snapshot:
	uv run sb snapshot --force

status:
	uv run sb status

launchd-install:
	./ops/launchd/install.sh

launchd-uninstall:
	./ops/launchd/install.sh --uninstall
