import sqlite3
from pathlib import Path


def migrate(database: Path):
    connection = sqlite3.connect(database)
    existing = {row[1] for row in connection.execute("PRAGMA table_info(observations)")}
    additions = {
        "inference_time_ms": "FLOAT NOT NULL DEFAULT 0",
        "model_name": "VARCHAR NOT NULL DEFAULT ''",
        "model_version": "VARCHAR NOT NULL DEFAULT ''",
        "iou_threshold": "FLOAT NOT NULL DEFAULT 0.7",
    }
    for name, definition in additions.items():
        if name not in existing:
            connection.execute(f"ALTER TABLE observations ADD COLUMN {name} {definition}")
    connection.commit()
    print([row[1] for row in connection.execute("PRAGMA table_info(observations)")])


if __name__ == "__main__":
    migrate(Path("backend/crackandtrack.db"))
