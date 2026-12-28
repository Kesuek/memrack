"""tests/daemon/test_jobs.py — the daemon ingest worker lifecycle.

The queue engine itself (`ltm/ingest.py`) is already covered in
`tests/core/ltm/test_ingest.py`; here a compact fake ingest backend exercises
the daemon's JobService: backend selection, honest unavailability, enqueue ->
queued job -> worker -> done, start/stop/restart lifecycle, startup recovery
and retention cleanup.
"""

import time

import pytest

from daemon import jobs

from ._fakes import FakeIngestBackend


def _wait_for(predicate, timeout=5.0, interval=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition not reached before timeout")


def _service(backend, **kwargs):
    options = {"retry_delay": 0.0, "idle_poll_s": 0.005}
    options.update(kwargs)
    return jobs.JobService(backend, **options)


def _wait_state(service, job_id, state="done", timeout=5.0):
    def check():
        job = service.job(job_id)
        return job if job is not None and job["state"] == state else None

    return _wait_for(check, timeout=timeout)


# --- backend selection ------------------------------------------------------


def test_ingest_capable_requires_add_source_and_the_coupling_surface():
    assert jobs.ingest_capable(FakeIngestBackend()) is True
    for attr in (
        "add_source",
        "queue_store",
        "store_lock",
        "ingest_ready",
        "embed_batch_size",
        "embed_batch",
        "prepare_chunks",
        "read_source",
        "write_source_batch",
        "finalize_source",
    ):
        partial = FakeIngestBackend()
        setattr(partial, attr, None)
        assert jobs.ingest_capable(partial) is False, attr
    assert jobs.ingest_capable(None) is False
    assert jobs.ingest_capable(object()) is False


def test_select_ingest_backend_picks_the_first_capable_member():
    fake = FakeIngestBackend()
    backends = {"base-db": object(), "zz-fake": fake, "aa-fake": FakeIngestBackend()}
    name, backend = jobs.select_ingest_backend(backends)
    assert name == "aa-fake"
    assert isinstance(backend, FakeIngestBackend)
    assert jobs.select_ingest_backend({"base-db": object()}) is None
    assert jobs.select_ingest_backend({}) is None
    assert jobs.select_ingest_backend(None) is None


def test_select_ingest_backend_accepts_an_iterable():
    fake = FakeIngestBackend()
    name, backend = jobs.select_ingest_backend([object(), fake])
    assert name == "fake"
    assert backend is fake


# --- honest unavailability --------------------------------------------------


def test_service_without_a_backend_answers_honestly():
    service = jobs.JobService(None)
    assert service.available is False
    assert service.running is False
    assert service.job(42) is None
    assert service.counts() == {}
    result = service.enqueue("src-a", text="line one")
    assert result["error_kind"] == "ingest_unavailable"
    assert "ingest" in result["error"]
    service.start()  # honest no-op: nothing to run
    assert service.running is False
    service.stop()
    summary = service.summary()
    assert summary == {
        "available": False,
        "running": False,
        "backend": None,
        "counts": {},
    }
    assert jobs.build_job_service({"base-db": object()}).available is False
    assert jobs.build_job_service({"fake": FakeIngestBackend()}).backend_name == "fake"


# --- enqueue -> worker -> done ----------------------------------------------


def test_enqueue_keeps_the_job_queued_until_the_worker_starts():
    fake = FakeIngestBackend()
    service = _service(fake)
    try:
        result = service.enqueue("src-a", text="line one\nline two")
        assert result["status"] == "queued"
        assert result["source_ref"] == "src-a"
        job_id = result["job_id"]
        job = service.job(job_id)
        assert job["state"] == "queued"
        assert job["chunks_done"] == 0
        assert fake.finalized == []
        service.start()
        done = _wait_state(service, job_id)
        assert done["chunks_done"] == done["chunks_total"] == 2
        assert done["progress"] == 1.0
        assert fake.finalized == ["src-a"]
    finally:
        service.stop()


def test_start_drains_an_enqueued_job_to_done():
    fake = FakeIngestBackend()
    service = _service(fake)
    service.start()
    try:
        assert service.running is True
        result = service.enqueue("src-a", text="line one\nline two\nline three")
        job_id = result["job_id"]
        done = _wait_state(service, job_id)
        assert done["state"] == "done"
        assert done["chunks_total"] == 3
        assert done["chunks_done"] == 3
        assert done["error"] is None
        assert fake.finalized == ["src-a"]
        assert [content for _idx, content in fake.chunks_of("src-a")] == [
            "line one",
            "line two",
            "line three",
        ]
    finally:
        service.stop()


def test_running_worker_picks_up_new_enqueues():
    fake = FakeIngestBackend()
    service = _service(fake)
    service.start()
    try:
        first = service.enqueue("src-a", text="first source line")
        _wait_state(service, first["job_id"])
        second = service.enqueue("src-b", text="second source line")
        _wait_state(service, second["job_id"])
        assert fake.finalized == ["src-a", "src-b"]
    finally:
        service.stop()


def test_worker_processes_multiple_queued_jobs_in_order():
    fake = FakeIngestBackend()
    service = _service(fake)
    try:
        first = service.enqueue("src-a", text="first line")
        second = service.enqueue("src-b", text="second line")
        service.start()
        _wait_state(service, first["job_id"])
        _wait_state(service, second["job_id"])
        assert fake.finalized == ["src-a", "src-b"]
    finally:
        service.stop()


def test_enqueue_with_path_lets_the_worker_read_the_source(tmp_path):
    source = tmp_path / "notes.md"
    source.write_text("alpha\nbeta\n", encoding="utf-8")
    fake = FakeIngestBackend()
    service = _service(fake)
    service.start()
    try:
        result = service.enqueue("src-path", path=str(source))
        done = _wait_state(service, result["job_id"])
        assert done["chunks_total"] == 2
        assert fake.reads == [str(source)]
        assert fake.finalized == ["src-path"]
    finally:
        service.stop()


# --- lifecycle --------------------------------------------------------------


def test_start_stop_lifecycle_stops_the_thread_and_restarts_cleanly():
    fake = FakeIngestBackend()
    service = _service(fake)
    service.start()
    assert service.running is True
    first = service.enqueue("src-a", text="first line")
    _wait_state(service, first["job_id"])
    service.stop()
    service.stop()  # idempotent
    assert service.running is False
    assert service.summary()["running"] is False
    service.start()  # restart after stop
    try:
        assert service.running is True
        second = service.enqueue("src-b", text="second line")
        _wait_state(service, second["job_id"])
        assert fake.finalized == ["src-a", "src-b"]
    finally:
        service.stop()
    assert service.running is False


def test_start_is_idempotent_and_processes_a_job_once():
    fake = FakeIngestBackend()
    service = _service(fake)
    try:
        service.start()
        service.start()
        assert service.running is True
        result = service.enqueue("src-a", text="only once")
        done = _wait_state(service, result["job_id"])
        assert done["state"] == "done"
        assert fake.finalized == ["src-a"]
    finally:
        service.stop()


def test_stop_before_start_is_a_safe_noop():
    service = _service(FakeIngestBackend())
    service.stop()
    assert service.running is False


# --- validation and lookup --------------------------------------------------


def test_enqueue_validation_errors_propagate():
    service = _service(FakeIngestBackend())
    try:
        with pytest.raises(ValueError):
            service.enqueue("   ", text="line one")
        with pytest.raises(ValueError):
            service.enqueue("src-a")
        with pytest.raises(ValueError):
            service.enqueue("src-a", text="line one", chunks_est=-1)
    finally:
        service.stop()


def test_job_lookup_validates_ids_and_answers_none_for_unknown():
    service = _service(FakeIngestBackend())
    try:
        assert service.job(424242) is None
        with pytest.raises(ValueError):
            service.job("1")
        with pytest.raises(ValueError):
            service.job(True)
    finally:
        service.stop()


# --- startup recovery and cleanup -------------------------------------------


def test_start_requeues_an_abandoned_running_row():
    fake = FakeIngestBackend()
    service = _service(fake)
    # A previous process claimed the row and died before finishing it.
    helper = jobs.IngestQueue(fake, auto_start=False)
    result = helper.enqueue("src-a", text="abandoned line")
    claimed = helper.claim_next()
    assert claimed is not None and claimed["source_ref"] == "src-a"
    assert service.job(result["job_id"])["state"] == "running"
    service.start()
    try:
        done = _wait_state(service, result["job_id"])
        assert done["state"] == "done"
        assert fake.finalized == ["src-a"]
    finally:
        service.stop()


def test_start_sweeps_old_terminal_rows():
    fake = FakeIngestBackend()
    service = _service(fake)
    try:
        service.start()
        result = service.enqueue("src-a", text="old job line")
        done = _wait_state(service, result["job_id"])
        fake.age_job_row(done["id"])
        service.stop()
        service.start()  # startup cleanup sweeps the old terminal row
        assert service.job(done["id"]) is None
    finally:
        service.stop()


def test_not_ready_backend_keeps_the_job_queued_honestly():
    fake = FakeIngestBackend(ready=False)
    service = _service(fake)
    service.start()
    try:
        result = service.enqueue("src-a", text="waiting line")
        time.sleep(0.1)
        job = service.job(result["job_id"])
        assert job["state"] == "queued"
        assert job["chunks_done"] == 0
        assert fake.finalized == []
    finally:
        service.stop()


def test_summary_reports_availability_backend_and_counts():
    fake = FakeIngestBackend()
    service = _service(fake)
    try:
        service.start()
        assert service.summary() == {
            "available": True,
            "running": True,
            "backend": "fake",
            "counts": {},
        }
        result = service.enqueue("src-a", text="queued line")
        _wait_state(service, result["job_id"])
        assert service.summary()["counts"] == {}
    finally:
        service.stop()
