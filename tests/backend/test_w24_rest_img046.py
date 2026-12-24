"""Lane w24-rest IMG-046 / GEM-056 (backend half): a failed image run is "failed" with its named reason.

The artist's window (Install 128): a Krea batch run whose VAEDecode ran out of CPU memory listed in /jobs/list as state
"done" with run.failed 1 and no reason. Now: (1) ComfyUI's execution_error naming memory becomes the finite code
``out_of_memory`` (every image adapter's failed branch reads it from /history); (2) a settled run with a failed member
is "failed" with that member's reason (run.failed counts them). Reference: ComfyUI's own history status messages; the
Resolve render queue marks a job failed when any of its clips failed. Red on 306caf0a.
"""
from __future__ import annotations

from tests.backend import test_jobs_list_route as base

import importlib

from tests.backend.test_image_edit import Modules
from tests.backend.helpers import own_name


def _gen(name):
    Modules.load()  # the plugin api registers the generation package as film_suite_generation
    return importlib.import_module(own_name("film_suite_generation") + "." + name)


OOM_ENTRY = {"status": {"status_str": "error", "completed": False, "messages": [
    ["execution_start", {"prompt_id": "p"}],
    ["execution_error", {"node_id": "8", "node_type": "VAEDecode", "exception_type": "RuntimeError",
                         "exception_message": "[enforce fail at alloc_cpu.cpp:121] data. DefaultCPUAllocator: not enough memory: you tried to allocate 1207959552 bytes."}],
]}}
OTHER_ENTRY = {"status": {"status_str": "error", "messages": [["execution_error", {"exception_type": "ValueError", "exception_message": "bad shape"}]]}}


def test_comfy_failure_names_out_of_memory_and_nothing_else():
    failure_reason = _gen("comfy_failure").failure_reason

    assert failure_reason(OOM_ENTRY) == "out_of_memory"
    assert failure_reason({"status": {"messages": [["execution_error", {"exception_type": "torch.OutOfMemoryError", "exception_message": "CUDA out of memory."}]]}}) == "out_of_memory"
    assert failure_reason(OTHER_ENTRY) == "execution_failed"
    assert failure_reason({}) == "execution_failed"


def test_every_image_adapter_reads_the_cause():
    import inspect

    compose, upscale, runtime, krea, qwen = (_gen(n) for n in ("image_compose", "image_upscale", "image_workflow_runtime",
                                                              "krea2_create_adapter", "qwen_image_edit_adapter"))
    _safe_reason = _gen("image_coordinator")._safe_reason

    for module in (compose, upscale, runtime, krea, qwen):
        source = inspect.getsource(module)
        assert "_comfy_failure_reason(entry)" in source and '"failed", reason="execution_failed")' not in source, module.__name__
    assert _safe_reason({"reason": "out_of_memory"}, "execution_failed") == "out_of_memory"


class FailedRunIsFailedTests(base.JobsListRouteTests):
    def _bound(self, job):
        job_id = job["image_producer_job_id"]
        self.stores.images.mark_submitting(job_id)
        self.stores.images.record_submission_attempt(job_id)
        self.stores.images.bind_provider_prompt(job_id, "provider-" + job_id)
        self.stores.images.transition(job_id, "running")
        return job_id

    def test_a_run_with_one_failed_member_is_failed_with_its_reason(self) -> None:
        members = [self.stores.image("op-oom" if i == 0 else f"op-oom:run-{i}", "ferryman at night") for i in range(2)]
        first, second = (self._bound(m) for m in members)
        self.stores.images.transition(first, "ready")
        self.stores.images.transition(second, "failed", reason="out_of_memory")
        jobs = [job for job in self.post(self.body()).json()["jobs"] if job["module"] == "image"]
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]["state"], "failed", jobs[0])
        self.assertEqual(jobs[0]["run"], {"size": 2, "settled": 2, "failed": 1})
        self.assertEqual(jobs[0]["reason_code"], "out_of_memory")
        self.assertEqual(jobs[0]["error"], "out_of_memory")

    def test_a_single_out_of_memory_job_names_its_code(self) -> None:
        job_id = self._bound(self.stores.image("op-one", "lone picture"))
        self.stores.images.transition(job_id, "failed", reason="out_of_memory")
        row = next(job for job in self.post(self.body()).json()["jobs"] if job["job_id"] == job_id)
        self.assertEqual((row["state"], row["reason_code"]), ("failed", "out_of_memory"))
