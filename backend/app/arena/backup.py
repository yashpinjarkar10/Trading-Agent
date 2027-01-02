"""Keeps Battle's database on a host whose disk is wiped at every restart.

BACKUP_DIR is a folder that outlives the server, such as a Hugging Face bucket
mounted into the Space. The database itself stays on the local disk, because
SQLite needs real file locks. A copy goes to the folder every minute if
something changed, and comes back when the server starts with an empty disk.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import pathlib
import shutil
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone

from app.config.settings import settings

logger = logging.getLogger(__name__)

EVERY = 60  # seconds
KEEP_DAYS = 7
NAME = "arena.sqlite"


class Backup:
    def __init__(self, database: str, folder: str):
        self.database, self.folder = pathlib.Path(database), pathlib.Path(folder)
        self.me, self.saved = uuid.uuid4().hex, None

    def start(self) -> None:
        """Bring the newest good copy back, then claim the folder. Raises if there
        are copies but none can be read: saving then would replace them with nothing."""
        if not self.folder.is_dir():
            raise RuntimeError(f"{self.folder} is not there")
        if not self.database.exists() or not self.database.stat().st_size:
            copies = [self.folder / NAME, *sorted(self.folder.glob("arena-*.sqlite"), reverse=True)]
            copies = [c for c in copies if c.exists()]
            for copy in copies:
                if self._restore(copy):
                    logger.info("Battle: restored %s", copy.name)
                    break
            else:
                if copies:
                    raise RuntimeError("no copy could be read")
        (self.folder / "owner").write_text(self.me)

    def _restore(self, copy: pathlib.Path) -> bool:
        self.database.parent.mkdir(parents=True, exist_ok=True)
        new = self.database.with_suffix(".restoring")
        try:
            shutil.copyfile(copy, new)
            with closing(sqlite3.connect(new)) as db:
                good = db.execute("PRAGMA integrity_check").fetchone()[0] == "ok" and db.execute("SELECT count(*) FROM players").fetchone()[0] > 0
            if good:
                for end in ("-wal", "-shm"):  # leftovers belong to the file being replaced
                    pathlib.Path(f"{self.database}{end}").unlink(missing_ok=True)
                os.replace(new, self.database)
            return good
        except (OSError, sqlite3.Error) as exc:
            logger.warning("Battle: %s is not usable (%s)", copy.name, exc)
            return False
        finally:
            new.unlink(missing_ok=True)

    def save(self) -> bool:
        """Copy the database out if it changed. False when there was nothing to do."""
        if not self.database.exists():
            return False
        # While a new version starts, the old server is still running. It must not
        # write over the copies of the one that took over.
        if (self.folder / "owner").read_text() != self.me:
            return False
        local = self.database.with_suffix(".copy")
        try:
            with closing(sqlite3.connect(self.database, timeout=15)) as db, closing(sqlite3.connect(local)) as out:
                db.backup(out)
                out.execute("PRAGMA journal_mode=DELETE")
            print_ = hashlib.sha256(local.read_bytes()).hexdigest()
            if print_ == self.saved:
                return False
            self._put(local, NAME)
            day = f"arena-{datetime.now(timezone.utc):%Y-%m-%d}.sqlite"
            if not (self.folder / day).exists():
                self._put(local, day)
                for old in sorted(self.folder.glob("arena-*.sqlite"))[:-KEEP_DAYS]:
                    old.unlink(missing_ok=True)
            self.saved = print_
            return True
        finally:
            local.unlink(missing_ok=True)

    def _put(self, local: pathlib.Path, name: str) -> None:
        # Written beside the old copy, then swapped in, so a crash halfway leaves the old one.
        new = self.folder / f"{name}.new"
        shutil.copyfile(local, new)
        os.replace(new, self.folder / name)


def open_backup() -> Backup | None:
    """Restores if needed. None when backups are off or can't be trusted."""
    if not settings.BACKUP_DIR:
        return None
    backup = Backup(settings.ARENA_DB_PATH, settings.BACKUP_DIR)
    try:
        backup.start()
        return backup
    except Exception:
        logger.exception("Battle: backups are OFF, new battles will be lost at the next restart")
        return None


async def keep_saving(backup: Backup) -> None:
    while True:
        await asyncio.sleep(EVERY)
        try:
            await asyncio.to_thread(backup.save)
        except Exception:
            logger.exception("Battle: the backup failed, trying again in a minute")
