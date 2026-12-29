"""Install the pinned public release without importing torch or starting a GUI."""
import hashlib
import json
import os
import shutil
import stat
import tempfile
import threading
import time
import zipfile
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, build_opener

SPEC = json.loads(Path(__file__).with_name("rubert-v9.json").read_text(encoding="utf8"))
DEST = Path(__file__).resolve().parents[2] / "models" / "rubert-v9"
BASE = "https://github.com/NikolayGrishan/ToxicityClassifier/releases/download"
CHUNK = 1024 ** 2
LOCK = threading.Lock()


class ModelError(RuntimeError):
    """Installation or integrity error suitable for display in the application."""


class SecureRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not newurl.lower().startswith("https://"):
            raise ModelError("Небезопасное перенаправление при скачивании.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def matches(path, meta):
    if path.is_symlink() or not path.is_file() or path.stat().st_size != meta["size"]:
        return False
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest() == meta["sha256"]


def valid(folder):
    return all(matches(folder / n, m) for n, m in SPEC["files"].items())


def download(path, notify):
    total = SPEC["archive"]["size"]
    url = f"{BASE}/{SPEC['tag']}/{SPEC['asset']}"
    client = build_opener(SecureRedirect())
    for attempt in range(3):
        try:
            with client.open(url, timeout=30) as response, path.open("wb") as out:
                done = 0
                notify(done, total)
                while block := response.read(CHUNK):
                    done += len(block)
                    if done > total:
                        raise ModelError("Размер загрузки превышает ожидаемый.")
                    out.write(block)
                    notify(done, total)
                if done != total:
                    raise ConnectionError("Неполная загрузка")
            return
        except HTTPError as e:
            e.close()
            if e.code in (401, 403, 404):
                raise ModelError(f"Релиз {SPEC['tag']} недоступен. Проверьте публикацию и права доступа или установите архив вручную.") from e
            if e.code < 500 or attempt == 2:
                raise ModelError(f"Ошибка GitHub HTTP {e.code}.") from e
        except (URLError, HTTPException, ConnectionError, TimeoutError) as e:
            if attempt == 2:
                raise ModelError("Загрузка прервана. Проверьте сеть или выберите локальный архив.") from e
        time.sleep(2**attempt)


def unpack(path, folder):
    if not matches(path, SPEC["archive"]):
        raise ModelError("Размер или SHA-256 архива не совпадает. Установка отменена.")
    with zipfile.ZipFile(path) as z:
        if sorted(z.namelist()) != sorted(SPEC["files"]):
            raise ModelError("Неожиданный состав архива.")
        for name, meta in SPEC["files"].items():
            info = z.getinfo(name)
            if info.file_size != meta["size"] or stat.S_IFMT(info.external_attr >> 16) not in (0, stat.S_IFREG):
                raise ModelError("Недопустимый тип или размер файла.")
            with z.open(info) as src, (folder / name).open("xb") as dst:
                shutil.copyfileobj(src, dst, CHUNK)
    if not valid(folder):
        raise ModelError("Файлы модели не прошли проверку SHA-256.")


def ensure_model(progress_callback=None, *, archive=None):
    """Return a verified directory. Callback receives (downloaded_bytes, total_bytes)."""
    try:
        with LOCK:
            return _ensure(progress_callback or (lambda done, total: None), archive)
    except (OSError, zipfile.BadZipFile) as e:
        raise ModelError(f"Не удалось установить модель: {e}") from e


def _ensure(notify, archive):
    manual = os.getenv("TOXIC_V9_DIR")
    dest = Path(manual) if manual else DEST
    if valid(dest):
        return dest
    if manual or dest.is_symlink() or getattr(dest, "is_junction", lambda: False)():
        raise ModelError("Проверьте указанный каталог модели. Автоматическая замена отключена.")
    if dest.exists() and (not dest.is_dir() or any(p.name not in SPEC["files"] or p.is_dir() for p in dest.iterdir())):
        raise ModelError("В каталоге модели есть посторонние файлы. Установка остановлена.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    needed = sum(m["size"] for m in SPEC["files"].values()) + 16 * CHUNK
    if archive is None:
        needed += SPEC["archive"]["size"]
    if shutil.disk_usage(dest.parent).free < needed:
        raise ModelError("Недостаточно места для установки модели.")
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "new"
        stage.mkdir()
        if archive is None:
            path = Path(tmp) / "download.part"
            download(path, notify)
        else:
            path = Path(archive)
        unpack(path, stage)
        backup = dest.with_name(dest.name + ".previous")
        moved = dest.exists()
        if moved:
            if backup.exists() or backup.is_symlink():
                raise ModelError("Сохранена предыдущая папка модели. Проверьте её перед заменой.")
            dest.rename(backup)
        try:
            stage.rename(dest)
        except OSError:
            if moved and backup.exists() and not dest.exists():
                backup.rename(dest)
            raise
        if moved and backup.exists() and not backup.is_symlink() and all(p.name in SPEC["files"] and p.is_file() for p in backup.iterdir()):
            shutil.rmtree(backup)
    return dest
