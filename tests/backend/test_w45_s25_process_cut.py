"""Real killed publication and a fresh Jobs look; fake provider, real project and ledger."""
from __future__ import annotations

import asyncio
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
from unittest import mock
from tests.backend.helpers import own_name

if __name__ == '__main__':
    _temp = Path(os.environ['TEMP']).resolve()
    assert Path(os.environ['LOCALAPPDATA']).resolve() == Path(os.environ['FILM_SUITE_TEST_SESSION_RECORDS']).resolve()
    assert Path(os.environ['LOCALAPPDATA']).resolve().is_relative_to(_temp)

from tests.backend import test_w45_s14_ingested_recovery as recovery

ROOT = Path(__file__).resolve().parents[2]


def child(home, project, project_id, scope, job_id, provider, marker, cut):
    # Check isolation before opening a root, ledger, or project in the child.
    temp = Path(os.environ['TEMP']).resolve()
    local = Path(os.environ['LOCALAPPDATA']).resolve()
    assert local == Path(os.environ['FILM_SUITE_TEST_SESSION_RECORDS']).resolve() and local.is_relative_to(temp), (temp, local)
    assert Path(home).resolve().is_relative_to(temp)
    from tests.backend.helpers import load_repository_plugin_api
    import httpx
    from fastapi import FastAPI
    api = load_repository_plugin_api()
    composition = importlib.import_module(own_name("film_suite_studio_core") + ".image_core.composition_root")
    adapter = importlib.import_module(own_name("film_suite_generation") + ".krea2_create_adapter")
    clientmod = importlib.import_module(own_name("film_suite_generation") + ".comfyui_client")
    def pause():
        Path(marker).write_text(cut, encoding='utf8')
        while True:
            time.sleep(1)
    async def poll(self, prompt, **kwargs):
        return adapter.PollOutcome('ready', 'ready', output_identity={
            'filename': 'output.png', 'subfolder': '', 'type': 'temp',
            'mime_type': 'image/png', 'extension': '.png'})
    async def view(self, ref):
        try:
            return Path(provider).read_bytes()
        except FileNotFoundError:
            raise clientmod.ComfyClientError('provider output gone', reason_code='unreachable', http_status=404)
    with mock.patch.object(api, '_active_hermes_home', return_value=Path(home)), \
         mock.patch.object(composition, '_active_hermes_home', return_value=Path(home)), \
         mock.patch.object(adapter.Krea2CreateAdapter, 'poll', poll), \
         mock.patch.object(clientmod.ComfyUIClient, 'view', view), \
         mock.patch.object(api, '_video_jobs_for_scope', return_value=[]):
        root = composition.ImageFilmCompositionRoot.open()
        try:
            root.open_project(Path(project), expected_project_id=project_id)
            handoff = api._image_operations_handoff(root, scope)
            collector = handoff.result_services()[0]
            ingestor = collector.ingestor
            store = ingestor.job_store
            if cut == 'after-fetch':
                original = collector._publish_on_thread
                def stop(*args, **kwargs):
                    pause()
                    return original(*args, **kwargs)
                collector._publish_on_thread = stop
            elif cut == 'after-stage':
                original = store.record_ingested
                def stop(*args, **kwargs):
                    pause()
                    return original(*args, **kwargs)
                store.record_ingested = stop
            elif cut == 'after-ingested':
                original = ingestor._link_no_replace
                def stop(*args, **kwargs):
                    pause()
                    return original(*args, **kwargs)
                ingestor._link_no_replace = stop
            elif cut == 'after-link':
                original = store.record_published
                def stop(*args, **kwargs):
                    pause()
                    return original(*args, **kwargs)
                store.record_published = stop
            app = FastAPI(); app.include_router(api.router)
            with mock.patch.object(api, '_IMAGE_FILM_ROOT', root):
                async def look():
                    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://t', timeout=30) as c:
                        response = await c.post('/jobs/list', json={'schema': 'studio.jobs-list/1', 'owner_scope': scope})
                        return response.json()
                result = asyncio.run(look())
            if cut == 'look':
                # The recovered collector and the real cross-process project lock are not left held.
                lock = collector._locks.get(job_id)
                assert lock is None or lock.acquire(False)
                if lock is not None:
                    lock.release()
                print('RESULT ' + json.dumps(result), flush=True)
        finally:
            root.close()


def test_disclosure_names_manual_resend_and_no_pre_record_recovery():
    disclosure = json.loads((ROOT / 'scripts/catalog-disclosures.json').read_text(encoding='utf8'))
    text = next(x for x in disclosure['background_workers'] if x.startswith('picture bring-home:'))
    assert 'submit a new run' in text
    assert 'not recovered from the stage' in text


class ProcessCutTests(recovery.IngestedRecoveryTests):
    def run_cut(self, boundary):
        job_id = self.rendered_not_collected(self.project_scope)
        home = Path(self.api._active_hermes_home())
        base = home.parent
        provider = base / 'provider.png'; provider.write_bytes(self.png)
        marker = base / 'paused'
        args = [str(home), str(base / 'project'), self.project_id, self.project_scope, job_id, str(provider), str(marker)]
        cmd = [sys.executable, '-m', 'tests.backend.test_w45_s25_process_cut', *args]
        proc = subprocess.Popen(cmd + [boundary], cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 90
            while not marker.exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(.05)
            if not marker.exists():
                if proc.poll() is None:
                    proc.kill()
                out, err = proc.communicate(timeout=10)
                self.fail(f'boundary {boundary} not reached: {out[-1000:]} {err[-3000:]}')
            self.assertEqual(marker.read_text(), boundary)
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.communicate(timeout=10)
        self.assertNotEqual(proc.returncode, 0)
        before = self.ledger_state(self.project_scope, job_id)
        self.assertEqual(before['state'], 'ready' if boundary in {'after-fetch', 'after-stage'} else 'ingested')
        stage = self.ingestor()._stage_path(before)
        media = self.ingestor().material_root / 'materials'
        if boundary in {'after-fetch', 'after-link'}:
            self.assertFalse(stage.exists())
        else:
            self.assertEqual(stage.read_bytes(), self.png)
        self.assertEqual(len(list(media.iterdir())), 1 if boundary == 'after-link' else 0)
        if boundary != 'after-fetch':
            provider.unlink()
        look = subprocess.run(cmd + ['look'], cwd=str(ROOT), capture_output=True, text=True, timeout=90)
        self.assertEqual(look.returncode, 0, look.stderr[-3000:])
        result_line = next((line[7:] for line in look.stdout.splitlines() if line.startswith('RESULT ')), None)
        self.assertIsNotNone(result_line, look.stdout[-2000:])
        result = json.loads(result_line)
        row = next(r for r in result['jobs'] if r['job_id'] == job_id)
        job = self.ledger_state(self.project_scope, job_id)
        if boundary == 'after-stage':
            # No durable digest/size exists yet: the survivor cannot safely be
            # attributed to this fetch. Make the missing output visible, and
            # prove the artist can submit a new job, not a hidden auto-retry.
            self.assertEqual((row['state'], row['raw_state'], row['reason_code']),
                             ('failed', 'quarantined', 'output_missing'))
            self.assertEqual(job['quarantine_reason'], 'output_missing')
            self.assertEqual(list(media.iterdir()), [])
            retry_id = self.rendered_not_collected(self.project_scope, 'a red apple')
            self.assertNotEqual(retry_id, job_id)
            self.assertEqual(self.listed(self.project_scope)[retry_id]['raw_state'], 'published')
            materials = list(media.iterdir())
            self.assertEqual(len(materials), 1)
            self.assertEqual(materials[0].read_bytes(), self.png)
            return
        self.assertEqual(row['raw_state'], 'published', (row, job))
        self.assertEqual(job['state'], 'published')
        materials = list(media.iterdir())
        self.assertEqual(len(materials), 1)
        self.assertEqual(materials[0].read_bytes(), self.png)

    def test_cut_after_fetch(self): self.run_cut('after-fetch')
    def test_cut_after_stage(self): self.run_cut('after-stage')
    def test_cut_after_ingested(self): self.run_cut('after-ingested')
    def test_cut_after_link(self): self.run_cut('after-link')


for _name in dir(recovery.IngestedRecoveryTests):
    if _name.startswith('test_'):
        setattr(ProcessCutTests, _name, None)

if __name__ == '__main__':
    child(*sys.argv[1:])
