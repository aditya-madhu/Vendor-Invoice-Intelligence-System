"""Install, train, and test in a local virtual environment."""

import argparse
from contextlib import closing
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=os.environ.get("VIIS_DB_PATH"), help="Path to the SQLite source")
    parser.add_argument("--serve", action="store_true", help="Start the local portal after tests")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 14):
        parser.error("Use Python 3.14.")
    if not args.db:
        parser.error("Pass --db or set VIIS_DB_PATH.")
    database = Path(args.db).expanduser().resolve()
    if not database.is_file():
        parser.error("The SQLite file does not exist.")
    try:
        with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
            connection.execute("PRAGMA schema_version").fetchone()
    except sqlite3.Error as exc:
        parser.error(f"Cannot read the configured SQLite database: {exc}")

    if sys.prefix != sys.base_prefix:
        interpreter = Path(sys.executable)
    else:
        environment = ROOT / ".venv"
        interpreter = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not interpreter.is_file():
            venv.EnvBuilder(with_pip=True).create(environment)
    env = dict(os.environ, VIIS_DB_PATH=str(database))

    def run(*arguments):
        subprocess.run([str(interpreter), *arguments], cwd=ROOT, env=env, check=True)

    run("-m", "pip", "install", "-r", "requirements-dev.txt")
    run("-m", "pip", "check")
    run("-m", "viis.train")
    run("-m", "pytest", "-q")
    if args.serve:
        run("-m", "streamlit", "run", "app.py", "--server.address", "127.0.0.1")


if __name__ == "__main__":
    main()
