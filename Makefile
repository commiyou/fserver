SHELL := /bin/sh

HOST ?= 0.0.0.0
PORT ?=
ARGS ?= .
PREFIX ?= $(HOME)/.local
BINDIR ?= $(PREFIX)/bin

.PHONY: help install sync run serve fp build

help:
	@printf '%s\n' \
		'Available targets:' \
		'  make install                 Install dependencies and fp in ~/.local/bin' \
		'  make sync                    Alias for make install' \
		'  make run                     Start fserver with reload (auto port from 8113 or PORT=...)' \
		'  make serve                   Start fserver without reload (auto port from 8113 or PORT=...)' \
		'  make fp ARGS="README.md"     Print fserver URLs' \
		'  make build                   Build a wheel package'

install:
	uv sync
	@mkdir -p "$(BINDIR)"
	@ln -sfn "$(CURDIR)/.venv/bin/fp" "$(BINDIR)/fp"
	@printf 'Installed fp to %s/fp\n' "$(BINDIR)"

sync: install

run:
	uv run python fserver.py --host $(HOST) $(if $(PORT),--port $(PORT),) --reload

serve:
	uv run python fserver.py --host $(HOST) $(if $(PORT),--port $(PORT),) --no-reload

fp:
	uv run fp $(ARGS)

build:
	uv build
