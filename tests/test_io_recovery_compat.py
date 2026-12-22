"""JSON recovery metadata must not disable existing cache and journal fallbacks."""
import numpy as np
import pytest

from mv_pipeline import cli_response, layer, recovery
from mv_pipeline.dance import fit
from mv_pipeline.fx import runs as fx_runs
from mv_pipeline.inspection import run as inspect_run
from mv_pipeline.io import PipelineError, RecoveryError, atomic_json, read_json
from orpheus_catalog.schemas import validation_errors

CORRUPT = [pytest.param(b'{', id='syntax'), pytest.param(b'\xff', id='encoding'),
           pytest.param(b'{"value":NaN}', id='nonfinite')]
KEY = {"color": [0.0, 255.0, 0.0], "tolerance": 0.22, "softness": 0.12,
       "spill": 1.0, "choke_px": 0.0, "feather_px": 0.0}
FIT = {"analysis_scale": 1.0, "x_smooth_s": 0.0, "ground_window_s": 0.0, "ground_smooth_s": 0.0}


class Source:
    """Actual pixel measurements with deterministic, tiny in-memory frames."""
    fps, width, height = 10.0, 8, 12
    def __init__(self):
        self.reads = 0
        self.frames = []
        for left in (1, 2):
            image = np.full((self.height, self.width, 3), [0, 255, 0], dtype=np.uint8)
            image[3:10, left:left + 4] = [200, 60, 120]
            self.frames.append(image)
    def read(self, index):
        self.reads += 1
        return self.frames[index] if index < len(self.frames) else None
    def ended_at(self, index):
        return index >= len(self.frames)


def load_fit(kind, source, out):
    if kind == 'fit':
        return fit.load(source, 'a' * 64, KEY, FIT, out)
    return fit.load_rows(source, 'a' * 64, KEY, 1.0, out)


@pytest.mark.parametrize('corrupt', CORRUPT)
@pytest.mark.parametrize('kind', ['fit', 'rows'])
def test_corrupt_dance_cache_rebuilds_then_reuses_actual_measurements(tmp_path, kind, corrupt):
    first = Source()
    expected, path = load_fit(kind, first, tmp_path)
    assert first.reads > 0 and expected['frames'] == 2
    path.write_bytes(corrupt)
    second = Source()
    rebuilt, rebuilt_path = load_fit(kind, second, tmp_path)
    assert second.reads > 0 and rebuilt_path == path and rebuilt == expected
    assert read_json(path) == expected
    cached = Source()
    assert load_fit(kind, cached, tmp_path)[0] == expected
    assert cached.reads == 0


@pytest.mark.parametrize('kind', ['fit', 'rows'])
@pytest.mark.parametrize('edit', ['missing', 'short', 'zero', 'changed', 'missing_check', 'bad_check', 'wrong_key'])
def test_valid_json_is_not_enough_to_reuse_dance_measurements(tmp_path, kind, edit):
    expected, path = load_fit(kind, Source(), tmp_path)
    marker = path.with_suffix('.check')
    data = read_json(path)
    if edit == 'missing':
        del data['cx']
    elif edit == 'short':
        data['cx'].pop()
    elif edit == 'zero':
        data['p90_height' if kind == 'fit' else 'frames'] = 0
    elif edit == 'changed':
        data['cx'][0] += 1
    elif edit == 'missing_check':
        marker.unlink()
    elif edit == 'bad_check':
        marker.write_bytes(b'{')
    elif edit == 'wrong_key':
        atomic_json(marker, fit._check('0' * 64, '1' * 64, data))
    atomic_json(path, data)
    new = Source()
    assert load_fit(kind, new, tmp_path) == (expected, path)
    assert new.reads > 0 and read_json(path) == expected
    another = Source()
    assert load_fit(kind, another, tmp_path) == (expected, path)
    assert another.reads == 0


def test_short_windows_cache_file_keeps_both_full_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(fit.sys, 'platform', 'win32')
    old = tmp_path / 'analysis' / ('a' * 64 + '-' + 'b' * 64 + '.json')
    path = fit.cache_path(tmp_path, 'a' * 64, 'b' * 64)
    assert path.parent == old.parent and len(path.name) == 69 < len(old.name)
    assert path != fit.cache_path(tmp_path, 'a' * 63 + '0', 'b' * 64)
    assert path != fit.cache_path(tmp_path, 'a' * 64, 'b' * 63 + '0')
    assert path.name == fit.cache_path(tmp_path / '別の場所', 'a' * 64, 'b' * 64).name


@pytest.mark.parametrize('corrupt', CORRUPT)
def test_inspection_runs_can_rebuild_a_corrupt_history(tmp_path, corrupt):
    path = tmp_path / inspect_run.RUNS
    path.write_bytes(corrupt)
    assert inspect_run.runs(tmp_path) == []
    assert path.read_bytes() == corrupt
    entry = {'run_id': 'next', 'status': 'running'}
    inspect_run._record_run(tmp_path, entry)
    assert inspect_run.runs(tmp_path) == [entry]


@pytest.mark.parametrize('corrupt', CORRUPT)
def test_inspection_rollback_retains_existing_results_for_unreadable_journal(tmp_path, corrupt):
    journal = tmp_path / inspect_run.JOURNAL
    journal.write_bytes(corrupt)
    report = tmp_path / 'inspect_report.json'
    report.write_bytes(b'previous report bytes')
    backup = tmp_path / '.previous-unknown'
    backup.mkdir()
    (backup / 'preserved.txt').write_bytes(b'previous backup')
    assert inspect_run._rollback(tmp_path) == '?'
    assert not journal.exists()
    assert report.read_bytes() == b'previous report bytes'
    assert (backup / 'preserved.txt').read_bytes() == b'previous backup'


@pytest.mark.parametrize('corrupt', CORRUPT)
def test_corrupt_frame_manifest_prevents_cache_reuse_without_losing_frames(tmp_path, corrupt):
    (tmp_path / 'frames.json').write_bytes(corrupt)
    frames = tmp_path / 'frames'; frames.mkdir()
    frame = frames / 'frame.png'; frame.write_bytes(b'preserved frame')
    assert layer.frames_intact(tmp_path) is False
    assert frame.read_bytes() == b'preserved frame'


@pytest.mark.parametrize('corrupt', CORRUPT)
def test_corrupt_orphan_manifest_does_not_block_other_orphan_cleanup(tmp_path, corrupt):
    bad = tmp_path / 'bad' / 'manifest.json'; bad.parent.mkdir()
    bad.write_bytes(corrupt)
    good = tmp_path / 'good' / 'manifest.json'
    atomic_json(good, {'status': 'running'})
    fx_runs.close_orphans(tmp_path)
    assert bad.read_bytes() == corrupt
    assert read_json(good)['status'] == 'failed'
    assert read_json(good)['error'].startswith('interrupted:')


@pytest.mark.parametrize('corrupt', CORRUPT)
def test_invalid_fx_index_preserves_legacy_guidance_and_recovery_metadata(tmp_path, corrupt):
    path = tmp_path / 'index.json'; path.write_bytes(corrupt)
    preserved = tmp_path / 'completed-run'; preserved.mkdir()
    (preserved / 'video.mp4').write_bytes(b'previous rendered video')
    with pytest.raises(PipelineError, match='壊れている場合') as caught:
        fx_runs.load_index(tmp_path)
    assert isinstance(caught.value, RecoveryError)
    payload = cli_response.failure('mv fx render', caught.value, argv=recovery.cli_argv('fx', 'render', 'shot.json'))
    assert not validation_errors('mv-response', payload)
    assert payload['error']['code'] == 'INVALID_JSON'
    item = payload['error']['recovery']['required_inputs'][0]
    assert item['path'] == str(path) and item['status'] == 'invalid' and item['kind'] == 'json'
    assert path.read_bytes() == corrupt
    assert (preserved / 'video.mp4').read_bytes() == b'previous rendered video'


@pytest.mark.parametrize('corrupt', CORRUPT)
def test_direct_invalid_json_retains_structured_error_details(tmp_path, corrupt):
    path = tmp_path / 'input.json'; path.write_bytes(corrupt)
    with pytest.raises(RecoveryError) as caught:
        read_json(path)
    payload = cli_response.failure('mv status', caught.value, argv=recovery.cli_argv('status', tmp_path))
    assert payload['error']['code'] == 'INVALID_JSON'
    assert not validation_errors('mv-response', payload)
    item = payload['error']['recovery']['required_inputs'][0]
    assert item['path'] == str(path) and item['status'] == 'invalid'
    if corrupt == b'{':
        assert item['evidence'] == {'line': 1, 'column': 2}
    elif corrupt == b'\xff':
        assert item['evidence']['encoding'] == 'utf-8'


@pytest.mark.parametrize('consumer', ['fit', 'rows', 'inspect_runs', 'rollback', 'frames', 'orphans', 'index'])
def test_cache_fallbacks_do_not_hide_unrelated_recovery_errors(tmp_path, monkeypatch, consumer):
    error = RecoveryError('unrelated producer failure')
    def fail(path):
        raise error
    if consumer in {'fit', 'rows'}:
        monkeypatch.setattr(fit, 'read_json', fail)
        if consumer == 'fit':
            path = fit.cache_path(tmp_path, 'a' * 64, fit.settings_digest(KEY, FIT))
        else:
            path = tmp_path / 'analysis' / f"{'a' * 16}-rows-{fit.rows_digest(KEY, 1.0)[:16]}.json"
        path.parent.mkdir(); path.write_text('{}', encoding='utf-8')
        call = lambda: load_fit(consumer, Source(), tmp_path)  # noqa: E731
    elif consumer in {'inspect_runs', 'rollback'}:
        monkeypatch.setattr(inspect_run, 'read_json', fail)
        (tmp_path / (inspect_run.RUNS if consumer == 'inspect_runs' else inspect_run.JOURNAL)).write_text('{}', encoding='utf-8')
        call = lambda: inspect_run.runs(tmp_path) if consumer == 'inspect_runs' else inspect_run._rollback(tmp_path)  # noqa: E731
    elif consumer == 'frames':
        monkeypatch.setattr(layer, 'read_json', fail)
        call = lambda: layer.frames_intact(tmp_path)  # noqa: E731
    else:
        monkeypatch.setattr(fx_runs, 'read_json', fail)
        if consumer == 'orphans':
            atomic_json(tmp_path / 'run' / 'manifest.json', {})
            call = lambda: fx_runs.close_orphans(tmp_path)  # noqa: E731
        else:
            (tmp_path / 'index.json').write_text('{}', encoding='utf-8')
            call = lambda: fx_runs.load_index(tmp_path)  # noqa: E731
    with pytest.raises(RecoveryError) as caught:
        call()
    assert caught.value is error
