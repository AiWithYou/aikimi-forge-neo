"""GPU使用権の内側で、待機中のモデルだけを保持・回収する。"""

import contextvars
import logging
import sys
import threading
import time
from contextlib import contextmanager

from modules_forge import gpu_fault

AUTO = "auto"
KEEP = "keep"
RELEASE = "release"
IDLE_SECONDS = 300
_engine = contextvars.ContextVar("gpu_engine", default="forge")
_resources = {}
_state_lock = threading.RLock()
_current_engine = None
_PUBLIC_ENGINES = {"forge", "qwen", "qwen_image21", "ming_image", "ming-image", "moss_image", "moss-image", "h3", "irodori", "clef", "flux3-klein", "yue2"}


def residency_snapshot():
    with _state_lock:
        mode = policy()
        countdown = None
        if mode == AUTO and _resources and not _active and _idle_since is not None:
            countdown = max(0, round(IDLE_SECONDS - (time.monotonic() - _idle_since)))
        return {"policy": mode, "active": _active,
                "current_engine": _current_engine if _current_engine in _PUBLIC_ENGINES else "studio" if _active else None,
                "residents": [{"engine": owner if owner in _PUBLIC_ENGINES else "studio",
                               "name": name if name in _PUBLIC_ENGINES else "model"}
                              for name, (owner, _) in _resources.items()],
                "idle_seconds_remaining": countdown, "fault_blocked": gpu_fault.STATE.blocked()}


_timer = None
_idle_since = None
_active = False
_log = logging.getLogger(__name__)


def policy():
    shared = sys.modules.get("modules.shared")
    value = getattr(getattr(shared, "opts", None), "aikimi_model_retention", KEEP)
    if value not in {AUTO, KEEP, RELEASE}:
        raise ValueError("生成後のモデル保持設定が不正です。")
    return value


@contextmanager
def engine_scope(engine):
    token = _engine.set(engine)
    try:
        yield
    finally:
        _engine.reset(token)


def release_resource(name):
    gpu_fault.STATE.ensure_available()
    entry = _resources.get(name)
    if entry is not None:
        try:
            entry[1]()  # 終了・退避の確認ができない限り、登録を消さない。
        except BaseException as exc:
            reason = gpu_fault.classify(exc)
            if reason:
                gpu_fault.STATE.trip(reason, "residency")
            raise
        with _state_lock:
            _resources.pop(name, None)
        gpu_fault.STATE.ensure_available()


def register(name, cleanup, engine):
    """呼び出し側はqueue_lockを保持し、cleanupはGPU待機をしない。"""
    with _state_lock:
        _resources[name] = (engine, cleanup)


def begin(engine):
    global _active, _timer, _current_engine
    gpu_fault.STATE.ensure_available()
    policy()
    if _timer is not None:
        _timer.cancel()
        _timer = None
    for name, (owner, _) in list(_resources.items()):
        if owner != engine:
            release_resource(name)
    if engine == "forge":
        from modules_forge.gpu_ownership import release_forge_vram

        register("forge", release_forge_vram, "forge")
    with _state_lock:
        _active = True
        _current_engine = engine


def stop_after_fault():
    """Forget CPU scheduling state without unloading models or touching CUDA."""
    global _active, _timer, _current_engine
    if _timer is not None:
        _timer.cancel()
        _timer = None
    with _state_lock:
        _active = False
        _current_engine = None


def finish():
    global _active, _idle_since, _timer
    stop_after_fault()
    if gpu_fault.STATE.blocked():
        return
    with _state_lock:
        _idle_since = time.monotonic()
    if policy() == RELEASE:
        for name in list(_resources):
            release_resource(name)
    elif policy() == AUTO and _resources:
        _timer = threading.Timer(IDLE_SECONDS, expire_idle)
        _timer.daemon = True
        _timer.start()


def expire_idle():
    from modules_forge.gpu_ownership import queue_lock

    if gpu_fault.STATE.blocked():
        return
    with engine_scope(None):
        try:
            # Read-only holders do not rearm this one-shot timer. Wait and recheck the deadline.
            queue_lock.acquire()
        except gpu_fault.GPUFaultError:
            return
        try:
            if policy() == AUTO and not _active and _idle_since is not None:
                if time.monotonic() - _idle_since >= IDLE_SECONDS:
                    for name in list(_resources):
                        release_resource(name)
        except Exception:
            _log.exception("待機モデルの自動解放に失敗しました")
        finally:
            queue_lock.release()


def release_idle():
    from modules_forge.gpu_ownership import queue_lock, release_forge_vram

    if gpu_fault.STATE.blocked():
        return gpu_fault.MESSAGE
    with engine_scope(None):
        try:
            acquired = queue_lock.acquire(False)
        except gpu_fault.GPUFaultError:
            return gpu_fault.MESSAGE
        if not acquired:
            return "生成中です。終了後に解放してください。"
        try:
            forge_registered = "forge" in _resources
            for name in list(_resources):
                release_resource(name)
            if not forge_registered:
                release_forge_vram()
            return "待機中のモデルを解放しました。"
        finally:
            queue_lock.release()


def apply_policy():
    from modules_forge.gpu_ownership import queue_lock

    if gpu_fault.STATE.blocked():
        return
    with engine_scope(None):
        try:
            acquired = queue_lock.acquire(False)
        except gpu_fault.GPUFaultError:
            return
        if acquired:
            try:
                finish()
            finally:
                queue_lock.release()
