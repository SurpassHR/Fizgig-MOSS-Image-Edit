"""Fizgig web-side Hugging Face Hub uploader reading directly from local disk."""

from __future__ import annotations

import json
import os
import re
import shutil
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".avif"}
_EPOCH_RE = re.compile(r"-(\d+)(?:\.safetensors|-state)?$")
_VERSION_SUFFIX_RE = re.compile(r"^(?P<base>.+?)[_-](?P<ver>v\d+)$", re.IGNORECASE)
_UPLOAD_LOCK = threading.RLock()
_ACTIVE_UPLOADS: set[str] = set()


def resolve_hf_token() -> str:
    for key in ("HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        value = os.environ.get(key)
        if value and value.strip():
            return value.strip()
    token_path = Path.home() / ".huggingface" / "token"
    try:
        return token_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _safe_slug(value: str, fallback: str = "item") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value or "").strip()).strip("._-")
    return cleaned[:96] or fallback


def _safe_path_segments(raw: str, fallback: str) -> str:
    parts = [
        re.sub(r"[^A-Za-z0-9._-]+", "_", part).strip("._")
        for part in str(raw or "").split("/")
    ]
    clean = [part for part in parts if part and part not in {".", ".."}]
    return "/".join(clean) or fallback


def split_target_and_version(lora: str, target: str = "") -> tuple[str, str]:
    clean_lora = str(lora or "").strip()
    clean_target = str(target or "").strip()
    if clean_target:
        if not clean_lora or clean_lora.lower() == clean_target.lower():
            return clean_target, "v1"
        for sep in ("_", "-"):
            prefix = f"{clean_target}{sep}"
            if clean_lora.lower().startswith(prefix.lower()) and len(clean_lora) > len(prefix):
                return clean_target, clean_lora[len(prefix):]
        m = _VERSION_SUFFIX_RE.match(clean_lora)
        if m:
            return clean_target, m.group("ver").lower()
        return clean_target, clean_lora
    m = _VERSION_SUFFIX_RE.match(clean_lora)
    if m:
        return m.group("base"), m.group("ver").lower()
    return clean_lora or "lora", "v1"


def format_repo_and_prefix(
    repo_template: str,
    path_template: str = "{version}",
    *,
    dataset: str = "",
    lora: str = "",
    target: str = "",
    version: str = "",
) -> tuple[str, str]:
    auto_target, auto_version = split_target_and_version(lora, target)
    clean_lora = _safe_slug(lora or target, "lora")
    clean_target = _safe_slug(target or auto_target or clean_lora, clean_lora)
    clean_dataset = _safe_slug(dataset or clean_lora, clean_lora)
    clean_version = _safe_slug(version or auto_version or "v1", "v1")
    values = {
        "dataset": clean_dataset,
        "lora": clean_lora,
        "target": clean_target,
        "version": clean_version,
    }
    raw_repo = str(repo_template or "").strip().format(**values)
    repo_parts = [p.strip() for p in raw_repo.split("/") if p.strip() and p.strip() not in {".", ".."}]
    repo = "/".join(repo_parts[:2])
    raw_prefix = str(path_template or "{version}").strip().format(**values)
    prefix = _safe_path_segments(raw_prefix, clean_version)
    return repo, prefix


def _lora_sort_key(path: Path, lora: str) -> tuple[int, int, str]:
    if path.name == f"{lora}.safetensors":
        return (1, 10**9, path.name)
    m = _EPOCH_RE.search(path.name)
    epoch = int(m.group(1)) if m else 0
    return (0, epoch, path.name)


def _resolve_dataset_dirs(
    output_dir: Path,
    *,
    dataset: str = "",
    dataset_dir: str = "",
    edit_dir: str = "",
    sample_ref_dir: str = "",
) -> list[tuple[str, Path]]:
    datasets_root = Path(output_dir).parent / "datasets"
    found: list[tuple[str, Path]] = []
    seen: set[Path] = set()

    def _add(name_prefix: str, candidate: Path | None) -> bool:
        if candidate is None or not candidate.is_dir():
            return False
        try:
            resolved = candidate.resolve()
        except OSError:
            resolved = candidate
        if resolved in seen:
            return False
        seen.add(resolved)
        found.append((f"{name_prefix}{candidate.name}.tar.gz", candidate))
        return True

    primary_dir: Path | None = None
    if dataset_dir.strip():
        cand = Path(dataset_dir.strip())
        if _add("", cand):
            primary_dir = cand
    if primary_dir is None and dataset.strip():
        for name_cand in (dataset.strip(), _safe_slug(dataset.strip(), "")):
            if not name_cand:
                continue
            cand = datasets_root / name_cand
            if _add("", cand):
                primary_dir = cand
                break

    if edit_dir.strip():
        _add("", Path(edit_dir.strip()))
    elif primary_dir is not None:
        _add("", primary_dir.parent / f"{primary_dir.name}_start")

    if sample_ref_dir.strip():
        _add("sample_refs_", Path(sample_ref_dir.strip()))
    elif primary_dir is not None:
        _add("sample_refs_", primary_dir.parent / "sample_refs" / primary_dir.name)

    return found


def collect_local_run_files(
    output_dir: Path,
    lora: str,
    *,
    include_loras: bool = True,
    include_samples: bool = True,
    include_states: bool = False,
    include_dataset: bool = True,
    dataset: str = "",
    dataset_dir: str = "",
    edit_dir: str = "",
    sample_ref_dir: str = "",
) -> list[dict[str, Any]]:
    root = Path(output_dir)
    if not lora or not root.is_dir():
        return []

    items: list[dict[str, Any]] = []
    if include_loras:
        lora_paths = [
            p
            for p in root.iterdir()
            if p.is_file()
            and p.suffix == ".safetensors"
            and (p.name == f"{lora}.safetensors" or p.name.startswith(f"{lora}-"))
        ]
        lora_paths.sort(key=lambda p: _lora_sort_key(p, lora))
        for p in lora_paths:
            items.append({
                "kind": "lora",
                "name": p.name,
                "path": str(p),
                "size": p.stat().st_size,
            })

    sample_dir = root / "sample"
    if include_samples and sample_dir.is_dir():
        sample_paths = sorted(
            (
                p
                for p in sample_dir.iterdir()
                if p.is_file()
                and p.suffix.lower() in _IMAGE_EXTS
                and p.name.startswith(f"{lora}_")
            ),
            key=lambda p: p.name,
        )
        for p in sample_paths:
            items.append({
                "kind": "sample",
                "name": p.name,
                "path": str(p),
                "size": p.stat().st_size,
            })

    if include_states:
        state_dirs = sorted(
            (
                p
                for p in root.iterdir()
                if p.is_dir()
                and (p.name == f"{lora}-state" or (p.name.startswith(f"{lora}-") and p.name.endswith("-state")))
            ),
            key=lambda p: p.name,
        )
        for d in state_dirs:
            items.append({
                "kind": "state",
                "name": f"{d.name}.tar.gz",
                "path": str(d),
                "size": None,
            })

    if include_dataset:
        for tar_name, d_path in _resolve_dataset_dirs(
            root,
            dataset=dataset,
            dataset_dir=dataset_dir,
            edit_dir=edit_dir,
            sample_ref_dir=sample_ref_dir,
        ):
            items.append({
                "kind": "dataset",
                "name": tar_name,
                "path": str(d_path),
                "size": None,
            })

    return items


def build_hf_urls(
    repo: str,
    prefix: str,
    files: list[dict[str, Any]],
    lora: str = "",
) -> tuple[str, str, list[dict[str, Any]]]:
    has_lora = any(item.get("kind") == "lora" for item in files)
    tree_subpath = f"{prefix}/loras" if has_lora else prefix
    repo_url = f"https://huggingface.co/{repo}/tree/main/{quote(tree_subpath, safe='/')}"

    enriched: list[dict[str, Any]] = []
    final_download_url = ""
    lora_files: list[dict[str, Any]] = []
    for item in files:
        repo_path = str(item.get("repoPath") or "").lstrip("/")
        dl_url = f"https://huggingface.co/{repo}/resolve/main/{quote(repo_path, safe='/')}"
        row = {**item, "downloadUrl": dl_url}
        enriched.append(row)
        if row.get("kind") == "lora":
            lora_files.append(row)

    if lora_files:
        exact = next(
            (f for f in lora_files if lora and str(f.get("name") or "") == f"{lora}.safetensors"),
            None,
        )
        chosen = exact or lora_files[-1]
        final_download_url = str(chosen.get("downloadUrl") or "")

    return repo_url, final_download_url, enriched


def status_path(user_data_dir: Path, lora: str, run_id: str = "") -> Path:
    key = _safe_slug(run_id or lora, "hf_run")
    return Path(user_data_dir) / "hf_uploads" / f"{key}.json"


def read_status(user_data_dir: Path, lora: str = "", run_id: str = "") -> dict[str, Any]:
    candidates = []
    if run_id:
        candidates.append(status_path(user_data_dir, lora, run_id))
    if lora:
        candidates.append(status_path(user_data_dir, lora, ""))
    for path in candidates:
        try:
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except (OSError, ValueError):
            continue
    return {"state": "idle", "lora": lora, "runId": run_id}


def write_status(
    user_data_dir: Path,
    lora: str,
    payload: dict[str, Any],
    run_id: str = "",
) -> Path:
    targets = [status_path(user_data_dir, lora, run_id)]
    if run_id and lora:
        targets.append(status_path(user_data_dir, lora, ""))
    encoded = json.dumps(payload, ensure_ascii=False, indent=2)
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(encoded, encoding="utf-8")
        os.replace(tmp, target)
    return targets[0]


def _pack_state_dir(src_dir: Path, dest_tar_gz: Path) -> int:
    with tarfile.open(dest_tar_gz, "w:gz") as tf:
        tf.add(src_dir, arcname=src_dir.name)
    return dest_tar_gz.stat().st_size


def upload_local_run(
    *,
    output_dir: Path,
    user_data_dir: Path,
    lora: str,
    repo: str,
    path_template: str = "{dataset}/{lora}",
    dataset: str = "",
    target: str = "",
    private: bool = True,
    include_loras: bool = True,
    include_samples: bool = True,
    include_states: bool = False,
    include_dataset: bool = True,
    dataset_dir: str = "",
    edit_dir: str = "",
    sample_ref_dir: str = "",
    delete_after_upload: bool = False,
    run_id: str = "",
    executor: str = "fizgig-host",
    api: Any = None,
) -> dict[str, Any]:
    clean_lora = str(lora or "").strip()
    if not clean_lora:
        raise ValueError("Missing lora name")
    resolved_repo, prefix = format_repo_and_prefix(
        repo, path_template, dataset=dataset, lora=clean_lora, target=target
    )
    if not resolved_repo or "/" not in resolved_repo:
        raise ValueError("Invalid HF repo template (expected owner/repo)")

    files = collect_local_run_files(
        Path(output_dir),
        clean_lora,
        include_loras=include_loras,
        include_samples=include_samples,
        include_states=include_states,
        include_dataset=include_dataset,
        dataset=dataset,
        dataset_dir=dataset_dir,
        edit_dir=edit_dir,
        sample_ref_dir=sample_ref_dir,
    )
    if not files:
        raise ValueError(f"No uploadable files found for {clean_lora} in {output_dir}")

    def _emit_status(patch: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "lora": clean_lora,
            "runId": run_id,
            "repo": resolved_repo,
            "prefix": prefix,
            "executor": executor,
            "updatedAt": int(time.time() * 1000),
            **patch,
        }
        write_status(user_data_dir, clean_lora, payload, run_id=run_id)
        return payload

    _emit_status({
        "state": "running",
        "done": 0,
        "total": len(files),
        "bytes": 0,
        "files": [],
        "skipped": [],
        "error": "",
    })

    try:
        if api is None:
            from huggingface_hub import HfApi

            tok = resolve_hf_token()
            api = HfApi(token=tok or None)

        api.create_repo(
            resolved_repo,
            repo_type="model",
            private=bool(private),
            exist_ok=True,
        )

        def _repo_path_of(item: dict[str, Any]) -> str:
            bucket = {"sample": "samples", "state": "states", "dataset": "dataset"}.get(str(item["kind"]), "loras")
            return f"{prefix}/{bucket}/{item['name']}"

        try:
            known = api.get_paths_info(
                resolved_repo,
                [_repo_path_of(item) for item in files],
                repo_type="model",
            )
            landed_before = {
                str(getattr(info, "path", "")): int(getattr(info, "size", 0) or 0)
                for info in known
            }
        except Exception:  # noqa: BLE001
            landed_before = {}

        uploaded: list[dict[str, Any]] = []
        skipped: list[str] = []
        total_bytes = 0

        with tempfile.TemporaryDirectory(prefix="fizgig-hf-") as tmp:
            tmp_dir = Path(tmp)
            for idx, item in enumerate(files, 1):
                repo_path = _repo_path_of(item)
                src_path = Path(str(item["path"]))
                expected = item.get("size")
                if isinstance(expected, int) and expected > 0 and landed_before.get(repo_path) == expected:
                    uploaded.append({
                        "kind": item["kind"],
                        "name": item["name"],
                        "repoPath": repo_path,
                        "size": expected,
                        "skipped": True,
                    })
                    total_bytes += expected
                elif item["kind"] in {"state", "dataset"}:
                    tar_path = tmp_dir / str(item["name"])
                    tar_size = _pack_state_dir(src_path, tar_path)
                    api.upload_file(
                        path_or_fileobj=str(tar_path),
                        path_in_repo=repo_path,
                        repo_id=resolved_repo,
                        repo_type="model",
                    )
                    tar_path.unlink(missing_ok=True)
                    uploaded.append({
                        "kind": item["kind"],
                        "name": item["name"],
                        "repoPath": repo_path,
                        "size": tar_size,
                        "skipped": False,
                    })
                    total_bytes += tar_size
                else:
                    file_size = src_path.stat().st_size
                    api.upload_file(
                        path_or_fileobj=str(src_path),
                        path_in_repo=repo_path,
                        repo_id=resolved_repo,
                        repo_type="model",
                    )
                    uploaded.append({
                        "kind": item["kind"],
                        "name": item["name"],
                        "repoPath": repo_path,
                        "size": file_size,
                        "skipped": False,
                    })
                    total_bytes += file_size

                _emit_status({
                    "state": "running",
                    "done": idx,
                    "total": len(files),
                    "currentFile": item["name"],
                    "bytes": total_bytes,
                })

        infos = api.get_paths_info(
            resolved_repo,
            [str(entry["repoPath"]) for entry in uploaded],
            repo_type="model",
        )
        landed_after = {
            str(getattr(info, "path", "")): int(getattr(info, "size", 0) or 0)
            for info in infos
        }
        missing = [
            str(entry["repoPath"])
            for entry in uploaded
            if landed_after.get(str(entry["repoPath"]), -1) != int(entry["size"])
        ]

        repo_url, final_download_url, enriched_files = build_hf_urls(
            resolved_repo, prefix, uploaded, lora=clean_lora
        )

        deleted_local = False
        if delete_after_upload and not missing:
            for item in files:
                if item.get("kind") == "dataset":
                    continue
                p = Path(str(item["path"]))
                try:
                    if p.is_dir():
                        shutil.rmtree(p, ignore_errors=True)
                    elif p.is_file():
                        p.unlink(missing_ok=True)
                except OSError:
                    pass
            deleted_local = True

        final_state = "done" if not missing else "partial"
        return _emit_status({
            "ok": not missing,
            "state": final_state,
            "done": len(enriched_files),
            "total": len(files),
            "bytes": total_bytes,
            "repoUrl": repo_url,
            "finalDownloadUrl": final_download_url,
            "files": enriched_files,
            "missing": missing,
            "skipped": skipped,
            "deletedLocal": deleted_local,
            "error": f"Remote verification missed {len(missing)} file(s)" if missing else "",
        })
    except Exception as exc:  # noqa: BLE001
        return _emit_status({
            "ok": False,
            "state": "error",
            "error": str(exc),
        })


def start_background_upload(
    *,
    output_dir: Path,
    user_data_dir: Path,
    lora: str,
    repo: str,
    path_template: str = "{dataset}/{lora}",
    dataset: str = "",
    target: str = "",
    private: bool = True,
    include_loras: bool = True,
    include_samples: bool = True,
    include_states: bool = False,
    include_dataset: bool = True,
    dataset_dir: str = "",
    edit_dir: str = "",
    sample_ref_dir: str = "",
    delete_after_upload: bool = False,
    run_id: str = "",
    executor: str = "auto",
) -> dict[str, Any]:
    clean_lora = str(lora or "").strip()
    if not clean_lora:
        raise ValueError("Missing lora")
    resolved_repo, prefix = format_repo_and_prefix(
        repo, path_template, dataset=dataset, lora=clean_lora, target=target
    )
    if not resolved_repo or "/" not in resolved_repo:
        raise ValueError("Invalid repo (expected owner/repo)")

    if os.environ.get("MODAL_TASK_ID") and executor in {"auto", "modal-cpu"}:
        try:
            import modal

            app_name = os.environ.get("FIZGIG_APP_NAME", "modal-fizgig").strip() or "modal-fizgig"
            fn = modal.Function.from_name(app_name, "upload_run_to_hf")
            call = fn.spawn(
                lora=clean_lora,
                repo=repo,
                path_template=path_template,
                dataset=dataset,
                target=target,
                private=bool(private),
                include_loras=bool(include_loras),
                include_samples=bool(include_samples),
                include_states=bool(include_states),
                include_dataset=bool(include_dataset),
                dataset_dir=dataset_dir,
                edit_dir=edit_dir,
                sample_ref_dir=sample_ref_dir,
                delete_after_upload=bool(delete_after_upload),
                run_id=run_id,
                output_dir=str(output_dir),
            )
            initial = {
                "state": "running",
                "lora": clean_lora,
                "runId": run_id,
                "repo": resolved_repo,
                "prefix": prefix,
                "executor": "modal-cpu",
                "modalCallId": str(getattr(call, "object_id", "") or ""),
                "done": 0,
                "total": 0,
                "updatedAt": int(time.time() * 1000),
            }
            write_status(user_data_dir, clean_lora, initial, run_id=run_id)
            return initial
        except Exception:  # noqa: BLE001 - fall back to local host thread
            pass

    key = _safe_slug(run_id or clean_lora, "hf_run")
    with _UPLOAD_LOCK:
        if key in _ACTIVE_UPLOADS:
            return read_status(user_data_dir, clean_lora, run_id)
        _ACTIVE_UPLOADS.add(key)

    initial = {
        "state": "running",
        "lora": clean_lora,
        "runId": run_id,
        "repo": resolved_repo,
        "prefix": prefix,
        "executor": "fizgig-host",
        "done": 0,
        "total": 0,
        "updatedAt": int(time.time() * 1000),
    }
    write_status(user_data_dir, clean_lora, initial, run_id=run_id)

    def _worker() -> None:
        try:
            upload_local_run(
                output_dir=output_dir,
                user_data_dir=user_data_dir,
                lora=clean_lora,
                repo=repo,
                path_template=path_template,
                dataset=dataset,
                target=target,
                private=bool(private),
                include_loras=bool(include_loras),
                include_samples=bool(include_samples),
                include_states=bool(include_states),
                include_dataset=bool(include_dataset),
                dataset_dir=dataset_dir,
                edit_dir=edit_dir,
                sample_ref_dir=sample_ref_dir,
                delete_after_upload=bool(delete_after_upload),
                run_id=run_id,
                executor="fizgig-host",
            )
        finally:
            with _UPLOAD_LOCK:
                _ACTIVE_UPLOADS.discard(key)

    threading.Thread(target=_worker, name=f"fizgig-hf-{key}", daemon=True).start()
    return initial

def restore_status_path(user_data_dir: Path, lora: str, run_id: str = "") -> Path:
    key = _safe_slug(run_id or lora, "hf_restore")
    return Path(user_data_dir) / "hf_restores" / f"{key}.json"


def read_restore_status(user_data_dir: Path, lora: str, run_id: str = "") -> dict[str, Any]:
    candidates = []
    if run_id:
        candidates.append(restore_status_path(user_data_dir, lora, run_id))
    if lora:
        candidates.append(restore_status_path(user_data_dir, lora, ""))
    for path in candidates:
        try:
            if path.is_file():
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
        except (OSError, ValueError):
            continue
    return {"state": "idle", "lora": lora, "runId": run_id}


def write_restore_status(user_data_dir: Path, lora: str, run_id: str, payload: dict[str, Any]) -> Path:
    targets = [restore_status_path(user_data_dir, lora, run_id)]
    if run_id and lora:
        targets.append(restore_status_path(user_data_dir, lora, ""))
    encoded = json.dumps(payload, ensure_ascii=False, indent=2)
    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(encoded, encoding="utf-8")
        os.replace(tmp, target)
    return targets[0]


def _safe_extract_tar(tar_path: Path, dest_dir: Path) -> str:
    """Safely extract a .tar.gz archive, blocking traversal and link escapes."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_root = dest_dir.resolve()
    top_names: set[str] = set()
    with tarfile.open(tar_path, "r:gz") as tf:
        members = tf.getmembers()
        for member in members:
            raw_name = member.name.replace("\\", "/")
            if not raw_name or raw_name.startswith("/"):
                raise ValueError(f"压缩包内存在非法绝对路径：{member.name}")
            parts = [p for p in raw_name.split("/") if p and p != "."]
            if not parts or any(p == ".." for p in parts):
                raise ValueError(f"压缩包内存在非法相对路径：{member.name}")
            if member.issym() or member.islnk() or member.isdev():
                raise ValueError(f"压缩包内不支持链接或设备文件：{member.name}")
            target = (dest_root / Path(*parts)).resolve()
            if dest_root != target and dest_root not in target.parents:
                raise ValueError(f"压缩包路径越界：{member.name}")
            top_names.add(parts[0])
        for member in members:
            raw_name = member.name.replace("\\", "/")
            parts = [p for p in raw_name.split("/") if p and p != "."]
            target = dest_root / Path(*parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, target.open("wb") as out:
                    while True:
                        chunk = src.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
    return sorted(top_names)[0] if len(top_names) == 1 else ""


def _resolve_extracted_folder_name(archive_name: str, prefix: str = "") -> str:
    stem = archive_name
    if prefix and stem.startswith(prefix):
        stem = stem[len(prefix):]
    if stem.endswith(".tar.gz"):
        stem = stem[:-7]
    return stem.strip().strip("/")


def restore_local_run_from_hf(
    *,
    output_dir: Path,
    datasets_dir: Path,
    user_data_dir: Path,
    lora: str,
    repo: str,
    state_repo_path: str,
    dataset_repo_paths: list[str] | None = None,
    run_id: str = "",
    family: str = "",
    values: dict[str, Any] | None = None,
    image_folder: str = "",
    epochs: int = 0,
    register_only: bool = False,
    force: bool = False,
    executor: str = "fizgig-host",
    download_fn: Any = None,
    register_history_fn: Any = None,
) -> dict[str, Any]:
    """Download HF state + dataset archives directly to local disk for cross-machine resume."""
    clean_lora = str(lora or "").strip()
    clean_repo = str(repo or "").strip()
    clean_state_repo_path = str(state_repo_path or "").strip().lstrip("/")
    if not clean_lora:
        raise ValueError("缺少 LoRA 名称")
    if not clean_repo or "/" not in clean_repo:
        raise ValueError("Hugging Face 仓库格式无效，需形如 owner/repo")
    if not clean_state_repo_path:
        raise ValueError("缺少 HF 续训 State 文件路径")

    out_root = Path(output_dir)
    ds_root = Path(datasets_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    ds_root.mkdir(parents=True, exist_ok=True)
    clean_ds_paths = [str(p or "").strip().lstrip("/") for p in (dataset_repo_paths or []) if str(p or "").strip()]
    total_steps = 1 + len(clean_ds_paths)

    status: dict[str, Any] = {
        "lora": clean_lora,
        "runId": run_id,
        "repo": clean_repo,
        "stateRepoPath": clean_state_repo_path,
        "executor": executor,
        "updatedAt": int(time.time() * 1000),
    }

    def _emit(patch: dict[str, Any]) -> dict[str, Any]:
        status.update(patch)
        status["updatedAt"] = int(time.time() * 1000)
        write_restore_status(user_data_dir, clean_lora, run_id, status)
        return dict(status)

    _emit({
        "ok": False,
        "state": "running",
        "done": 0,
        "total": total_steps,
        "currentFile": Path(clean_state_repo_path).name,
        "error": "",
    })

    try:
        state_archive_name = Path(clean_state_repo_path).name
        expected_state_name = _resolve_extracted_folder_name(state_archive_name)
        restored_state_dir = out_root / expected_state_name if expected_state_name else out_root
        restored_dataset_dir = ""
        restored_edit_dir = ""
        restored_ref_dir = ""
        restored_files: list[str] = []

        if not register_only:
            hf_tok = resolve_hf_token()
            if download_fn is None:
                from huggingface_hub import hf_hub_download

                def _default_dl(repo_id: str, filename: str, local_dir: str) -> str:
                    return hf_hub_download(
                        repo_id=repo_id,
                        filename=filename,
                        repo_type="model",
                        token=hf_tok or None,
                        local_dir=local_dir,
                    )

                dl_fn = _default_dl
            else:
                dl_fn = download_fn

            with tempfile.TemporaryDirectory(prefix="hf-restore-") as tmp:
                # 1. Restore newest -state archive
                if force or not (expected_state_name and (out_root / expected_state_name).is_dir()):
                    local_tar = Path(dl_fn(clean_repo, clean_state_repo_path, tmp))
                    top = _safe_extract_tar(local_tar, out_root)
                    if top:
                        restored_state_dir = out_root / top
                restored_files.append(clean_state_repo_path)
                _emit({
                    "state": "running",
                    "done": 1,
                    "total": total_steps,
                    "currentFile": state_archive_name,
                })

                # 2. Restore dataset / _start / sample_refs archives
                for idx, ds_repo_path in enumerate(clean_ds_paths, start=2):
                    arch_name = Path(ds_repo_path).name
                    is_refs = arch_name.startswith("sample_refs_")
                    dest_base = ds_root / "sample_refs" if is_refs else ds_root
                    expected_name = _resolve_extracted_folder_name(
                        arch_name, prefix="sample_refs_" if is_refs else ""
                    )
                    target_dir = dest_base / expected_name if expected_name else dest_base
                    if force or not (expected_name and target_dir.is_dir()):
                        local_ds_tar = Path(dl_fn(clean_repo, ds_repo_path, tmp))
                        top = _safe_extract_tar(local_ds_tar, dest_base)
                        if top:
                            target_dir = dest_base / top
                    if is_refs:
                        restored_ref_dir = str(target_dir)
                    elif target_dir.name.endswith("_start"):
                        restored_edit_dir = str(target_dir)
                    elif not restored_dataset_dir:
                        restored_dataset_dir = str(target_dir)
                    restored_files.append(ds_repo_path)
                    _emit({
                        "state": "running",
                        "done": idx,
                        "total": total_steps,
                        "currentFile": arch_name,
                    })
        else:
            for ds_repo_path in clean_ds_paths:
                arch_name = Path(ds_repo_path).name
                is_refs = arch_name.startswith("sample_refs_")
                dest_base = ds_root / "sample_refs" if is_refs else ds_root
                expected_name = _resolve_extracted_folder_name(
                    arch_name, prefix="sample_refs_" if is_refs else ""
                )
                target_dir = dest_base / expected_name if expected_name else dest_base
                if is_refs and target_dir.is_dir():
                    restored_ref_dir = str(target_dir)
                elif target_dir.name.endswith("_start") and target_dir.is_dir():
                    restored_edit_dir = str(target_dir)
                elif not restored_dataset_dir and target_dir.is_dir():
                    restored_dataset_dir = str(target_dir)
                restored_files.append(ds_repo_path)

        if not restored_state_dir.is_dir():
            raise FileNotFoundError(f"未找到已解压的续训 State 目录：{restored_state_dir}")

        effective_image_folder = str(restored_dataset_dir or image_folder or "").strip()
        effective_values = dict(values) if isinstance(values, dict) else {}
        if restored_edit_dir:
            effective_values["FAMILY_EDIT_DIR"] = restored_edit_dir
        if restored_ref_dir:
            effective_values["SAMPLE_REFERENCE_DIR"] = restored_ref_dir
        if epochs and int(epochs) > 0:
            effective_values["MAX_TRAIN_EPOCHS"] = str(int(epochs))

        restored_run_id = str(run_id or "").strip() or f"hf_{_safe_slug(clean_lora, 'run')}"
        if callable(register_history_fn):
            registered = register_history_fn({
                "id": restored_run_id,
                "lora": clean_lora,
                "family": str(family or "").strip(),
                "values": effective_values,
                "image_folder": effective_image_folder,
                "output_dir": str(out_root),
                "state_dir": str(restored_state_dir),
                "epochs": int(epochs or 0),
                "continue": True,
            })
            if isinstance(registered, str) and registered.strip():
                restored_run_id = registered.strip()

        return _emit({
            "ok": True,
            "state": "done",
            "done": total_steps,
            "total": total_steps,
            "runId": restored_run_id,
            "stateDir": str(restored_state_dir),
            "datasetDir": effective_image_folder,
            "editDir": restored_edit_dir,
            "sampleRefDir": restored_ref_dir,
            "files": restored_files,
            "error": "",
        })
    except Exception as exc:  # noqa: BLE001
        return _emit({
            "ok": False,
            "state": "error",
            "error": str(exc),
        })


_ACTIVE_RESTORES: set[str] = set()


def start_background_restore(
    *,
    output_dir: Path,
    datasets_dir: Path,
    user_data_dir: Path,
    lora: str,
    repo: str,
    state_repo_path: str,
    dataset_repo_paths: list[str] | None = None,
    run_id: str = "",
    family: str = "",
    values: dict[str, Any] | None = None,
    image_folder: str = "",
    epochs: int = 0,
    register_only: bool = False,
    force: bool = False,
    executor: str = "fizgig-host",
    register_history_fn: Any = None,
) -> dict[str, Any]:
    """Start HF restore synchronously (when register_only=True) or in a background thread."""
    clean_lora = str(lora or "").strip()
    if not clean_lora:
        raise ValueError("缺少 LoRA 名称")
    if register_only:
        return restore_local_run_from_hf(
            output_dir=output_dir,
            datasets_dir=datasets_dir,
            user_data_dir=user_data_dir,
            lora=clean_lora,
            repo=repo,
            state_repo_path=state_repo_path,
            dataset_repo_paths=dataset_repo_paths,
            run_id=run_id,
            family=family,
            values=values,
            image_folder=image_folder,
            epochs=epochs,
            register_only=True,
            force=force,
            executor=executor,
            register_history_fn=register_history_fn,
        )

    key = _safe_slug(run_id or clean_lora, "hf_restore")
    with _UPLOAD_LOCK:
        if key in _ACTIVE_RESTORES:
            return read_restore_status(user_data_dir, clean_lora, run_id)
        _ACTIVE_RESTORES.add(key)

    clean_ds_paths = [str(p or "").strip().lstrip("/") for p in (dataset_repo_paths or []) if str(p or "").strip()]
    initial = {
        "ok": False,
        "state": "running",
        "lora": clean_lora,
        "runId": run_id,
        "repo": repo,
        "stateRepoPath": state_repo_path,
        "executor": executor,
        "done": 0,
        "total": 1 + len(clean_ds_paths),
        "updatedAt": int(time.time() * 1000),
    }
    write_restore_status(user_data_dir, clean_lora, run_id, initial)

    def _worker() -> None:
        try:
            restore_local_run_from_hf(
                output_dir=output_dir,
                datasets_dir=datasets_dir,
                user_data_dir=user_data_dir,
                lora=clean_lora,
                repo=repo,
                state_repo_path=state_repo_path,
                dataset_repo_paths=clean_ds_paths,
                run_id=run_id,
                family=family,
                values=values,
                image_folder=image_folder,
                epochs=epochs,
                register_only=False,
                force=force,
                executor=executor,
                register_history_fn=register_history_fn,
            )
        finally:
            with _UPLOAD_LOCK:
                _ACTIVE_RESTORES.discard(key)

    threading.Thread(target=_worker, name=f"fizgig-hf-restore-{key}", daemon=True).start()
    return initial
