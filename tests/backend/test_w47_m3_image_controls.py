"""H3 Image dependent controls work at reduced step counts, offline."""
import pytest
import subprocess
import asyncio
import importlib
import json
from tests.backend.test_w46_h3image_create import adapter, request, ROOT, TARGET, _fixture_engine
from tests.backend.helpers import own_name


def test_page_tracks_only_artist_set_controls(tmp_path):
    script = tmp_path / 'page.cjs'
    script.write_text(r"""
const fs = require('fs'), vm = require('vm'), assert = require('assert');
let source = fs.readFileSync(process.argv[2], 'utf8').split('// w31-fix4')[0];
source = source.replace(/^import .*;\s*$/gm, '').replace('export function useImageTarget', 'function useImageTarget');
let state = [], cursor = 0, calls = [];
const ctx = { IMAGE_PRESENTATION: {family: {id:'minimax_h3_image'}},
 storageGet: (key, fallback) => fallback, storageSet: () => {}, imageVariantRunnable: () => true,
 rest: (url, options) => {calls.push(options.body); return Promise.resolve({state:'ready_static'});},
 useState: init => {const i=cursor++; if (!(i in state)) state[i]=typeof init==='function'?init():init;
   return [state[i], value => {state[i] = typeof value==='function'?value(state[i]):value}];},
 useEffect: fn => fn(), captionPromptNote: () => '' };
vm.createContext(ctx); vm.runInContext(source + '\nthis.hook=useImageTarget', ctx);
const descriptor={target_id:'h3',request_schema:'s',controls:[{id:'steps',default:6},{id:'switch_at',default:3}],media_roles:[]};
const catalog={families:[{id:'minimax_h3_image',variants:[{id:'create',workflow:descriptor}]}]};
function render(){cursor=0; return ctx.hook(catalog,'create','scope')}
let target=render(); assert.deepStrictEqual(JSON.parse(JSON.stringify(calls.at(-1).controls)), {});
target.setControl('steps',2); target=render();
assert.deepStrictEqual(JSON.parse(JSON.stringify(calls.at(-1).controls)), {steps:2});
target.setControl('switch_at',3); target=render();
assert.deepStrictEqual(JSON.parse(JSON.stringify(calls.at(-1).controls)), {steps:2,switch_at:3});
assert.deepStrictEqual(JSON.parse(JSON.stringify(target.requestControls)), {steps:2,switch_at:3});
""", encoding='utf-8')
    result = subprocess.run(['node', str(script), str(ROOT / 'desktop/film-suite/src/image/workbench/parts/use-image-target.js')], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr



def test_hermes_gets_same_plain_refusal():
    from tests.backend import test_image_edit as support
    from tests.backend.test_agent_route_tools import load_tools

    async def go():
        scene = support.RouteTests()
        await scene.asyncSetUp()
        try:
            with _fixture_engine(scene):
                importlib.import_module(own_name("film_suite_generation") + ".image_readiness")._CACHE.clear()
                body = {'schema': 'studio.image-workflow-request/1', 'owner_scope': support.SCOPE,
                        'operation_id': 'imgop_' + '4' * 32, 'target_id': TARGET, 'prompt': 'A boat',
                        'controls': {'steps': 2, 'switch_at': 2}, 'references': []}
                result = json.loads(await load_tools().handlers_for(scene.api)['continuo_image_workflow_submit'](body))
                assert not result['ok'], result
                assert 'Switch at' in json.dumps(result), result
                assert not scene.engine.submits
        finally:
            await scene.asyncTearDown()
    asyncio.run(go())


def test_untouched_dependent_defaults_are_clamped_to_steps(adapter):
    graph = adapter.compile(request(steps=2, megapixels=20))
    assert graph['14']['inputs']['step'] < 2
    assert graph['43']['inputs']['start_at_step'] < 2


@pytest.mark.parametrize('steps', [1, 2, 6])
def test_default_and_explicit_boundary_values_compile(adapter, steps):
    default = adapter.compile(request(steps=steps, megapixels=20))
    assert 0 <= default['14']['inputs']['step'] < steps
    assert 0 <= default['43']['inputs']['start_at_step'] < steps
    explicit = adapter.compile(request(steps=steps, megapixels=20, switch_at=steps - 1, second_pass_start=0))
    assert explicit['14']['inputs']['step'] == steps - 1
    assert explicit['43']['inputs']['start_at_step'] == 0


@pytest.mark.parametrize('control', ['switch_at', 'second_pass_start'])
def test_explicit_dependent_value_outside_steps_is_refused(adapter, control):
    with pytest.raises(ValueError) as exc:
        adapter.compile(request(steps=2, megapixels=20, **{control: 2}))
    assert getattr(exc.value, 'control', None) == control
    assert 'step' in str(exc.value).lower()
