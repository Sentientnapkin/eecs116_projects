#!/bin/sh
set -eu
cd "$(dirname "$0")"
exec /data/backups/rganapa/Sebastian/venv-teacher/bin/python analyze.py
