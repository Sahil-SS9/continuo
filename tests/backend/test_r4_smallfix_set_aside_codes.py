"""Issue #44: only what this version provably does not know is set aside; everything that looks
like damage or tampering refuses the ledger, as before the set-aside rule.

Set aside (closed list): ``workflow-pin-unknown`` (the snapshot names a workflow pin this version does not know)
and ``job-schema`` (the envelope names a later version of the job format, ``studio.image-producer-job/<n>``, n > 1).
Every other contract refusal of a row whose columns agree with its envelope (a state no version has, an earlier or
malformed schema name, a changed snapshot, an extra envelope field) refuses the ledger on open and on every write.
"""
from __future__ import annotations

import json
import sqlite3
from unittest import mock

import pytest

from tests.backend.test_r4_smallfix_unreadable_store import _unknown, ledger  # noqa: F401


def _rewrite(ledger, job_id, change):
    """Change the envelope of ``job_id`` and its columns TOGETHER (the row stays consistent)."""
    connection = sqlite3.connect(ledger.db)
    try:
        job = json.loads(connection.execute("SELECT job_json FROM image_producer_jobs WHERE image_producer_job_id = ?",
                                            (job_id,)).fetchone()[0])
        change(job)
        connection.execute("UPDATE image_producer_jobs SET job_json = ?, state = ? WHERE image_producer_job_id = ?",
                           (ledger.contract.canonical_bytes(job).decode("utf-8"), job["state"], job_id))
        connection.commit()
    finally:
        connection.close()


def _set(key, value):
    def change(job):
        job[key] = value
    return change


def test_the_set_aside_codes_are_a_closed_list(ledger):
    module = ledger.module
    assert module.SET_ASIDE_CODES == frozenset({"workflow-pin-unknown", "job-schema"})
    assert set(module.UNREADABLE_REASONS) == set(module.SET_ASIDE_CODES)
    assert module.unreadable_reason("workflow-pin-unknown") == "made with a workflow this version does not know"
    assert module.unreadable_reason("job-schema") == "written by a later version of Continuo"


def test_a_later_job_format_is_set_aside_and_named(ledger):
    first = ledger.first["image_producer_job_id"]
    _rewrite(ledger, first, _set("schema", "studio.image-producer-job/3"))
    store = ledger.module.ImageProducerJobStore(ledger.db)
    try:
        assert [(u["image_producer_job_id"], u["reason_code"], u["reason"]) for u in store.unreadable_jobs()] == [
            (first, "job-schema", "written by a later version of Continuo")]
        with pytest.raises(ledger.module.ImageJobUnreadableError):
            store.get_job(first)
        assert store.transition(ledger.second["image_producer_job_id"], "failed")["state"] == "failed"
    finally:
        store.close()


def test_the_workflow_pin_case_is_still_set_aside(ledger):
    with _unknown(ledger):
        store = ledger.module.ImageProducerJobStore(ledger.db)
        try:
            assert [u["reason_code"] for u in store.unreadable_jobs()] == ["workflow-pin-unknown"]
        finally:
            store.close()


@pytest.mark.parametrize("name,change", [
    ("state_bogus", _set("state", "bogus")),  # base refuses; a set-aside rule must not hide it
    ("schema_earlier", _set("schema", "studio.image-producer-job/0")),
    ("sampling_envelope_without_sampling", _set("schema", "studio.image-producer-job/2")),
    ("schema_garbage", _set("schema", "studio.image-producer-job/2x")),
    ("schema_other_family", _set("schema", "studio.image-state/2")),
    ("extra_field", _set("added_by_hand", 1)),
    ("attempt_out_of_range", _set("attempt", 99)),
])
def test_a_consistent_change_this_version_could_know_refuses_the_ledger(ledger, name, change):
    first, second = ledger.first["image_producer_job_id"], ledger.second["image_producer_job_id"]
    store = ledger.module.ImageProducerJobStore(ledger.db)  # opened before the change: its writes must refuse too
    try:
        _rewrite(ledger, first, change)
        with pytest.raises(ledger.module.ImageSchemaError) as refused:
            ledger.module.ImageProducerJobStore(ledger.db)
        assert not isinstance(refused.value, ledger.module.ImageJobUnreadableError), name
        with pytest.raises(ledger.module.ImageSchemaError) as refused:
            store.transition(second, "failed")
        assert not isinstance(refused.value, ledger.module.ImageJobUnreadableError), name
        assert all(u["image_producer_job_id"] != first for u in store.unreadable_jobs()), "never named as set aside"
    finally:
        store.close()


def test_a_later_job_format_with_its_columns_disagreeing_is_refused(ledger):
    first = ledger.first["image_producer_job_id"]
    _rewrite(ledger, first, _set("schema", "studio.image-producer-job/3"))
    ledger.sql("UPDATE image_producer_jobs SET state = 'published' WHERE image_producer_job_id = ?", first)
    with pytest.raises(ledger.module.ImageSchemaError) as refused:
        ledger.module.ImageProducerJobStore(ledger.db)
    assert not isinstance(refused.value, ledger.module.ImageJobUnreadableError)


def _row(ledger, job_id):
    connection = sqlite3.connect(ledger.db)
    connection.row_factory = sqlite3.Row
    try:
        return connection.execute("SELECT * FROM image_producer_jobs WHERE image_producer_job_id = ?", (job_id,)).fetchone()
    finally:
        connection.close()


def test_only_a_contract_refusal_is_set_aside_never_a_schema_error_whatever_its_text(ledger):
    """A schema error (damage) is never set aside, even one whose text happens
    to be a set-aside code; the same code as a contract refusal is (the positive control). Today no schema error carries
    that text, so the rule is pinned here on its own instead of through a real envelope."""
    module = ledger.module
    row = _row(ledger, ledger.old["image_producer_job_id"])  # a consistent row (columns agree with its envelope)

    def raising(error):
        def validate(*_args, **_kwargs):
            raise error
        return validate
    with mock.patch.object(module, "validate_job", raising(module.ContractError("workflow-pin-unknown"))):
        assert module.ImageProducerJobStore._set_aside_code(row) == "workflow-pin-unknown"
    with mock.patch.object(module, "validate_job", raising(module.ImageSchemaError("workflow-pin-unknown"))):
        assert module.ImageProducerJobStore._set_aside_code(row) is None


def test_a_later_format_is_only_ever_a_higher_number_than_the_one_this_version_writes(ledger):
    """The latest recognized envelope sets the ceiling, not the artifact reference format."""
    module = ledger.module
    name = "studio.image-producer-job/{}".format
    assert module.IMAGE_SAMPLING_JOB_SCHEMA == name(2)
    assert [module._later_job_schema(name(n)) for n in (1, 2, 3, 10)] == [False, False, True, True]
    with mock.patch.object(module, "IMAGE_SAMPLING_JOB_SCHEMA", name(3)):
        assert [module._later_job_schema(name(n)) for n in (1, 2, 3, 4)] == [False, False, False, True]
