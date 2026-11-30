import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bench'))
import harness
import metrics
from parity import save_results
from validation import validate_asset, validate_stages

DEVICE = os.environ.get('DEVICE', 'cpu')


@pytest.mark.parametrize('field,value', [('vertices', float('inf')), ('vertices', float('nan')),
                                         ('attrs', float('nan')), ('attrs', float('-inf')),
                                         ('faces', -1), ('faces', 3)])
def test_invalid_mesh_rejected(field, value):
    mesh = SimpleNamespace(vertices=torch.zeros(3, 3, device=DEVICE), attrs=torch.zeros(3, 6, device=DEVICE),
                           faces=torch.tensor([[0, 1, 2]], dtype=torch.int32, device=DEVICE))
    assert harness.check_outputs(mesh)['faces_max'] == 2
    getattr(mesh, field)[0, 0] = value
    with pytest.raises(RuntimeError, match='invalid outputs'):
        harness.check_outputs(mesh)


def test_no_records_fails_before_loading_model(tmp_path):
    image_dir = tmp_path / 'images'
    image_dir.mkdir()
    for i in range(9):
        (image_dir / f'{i}.webp').touch()
    output = tmp_path / 'parity.json'
    proc = subprocess.run([sys.executable, str(ROOT / 'bench/parity.py'), '--image-dir', str(image_dir),
                           '--records', str(tmp_path), '--out', str(output)], capture_output=True, text=True)
    assert proc.returncode != 0 and 'missing reference records' in proc.stderr
    assert not output.exists()


def test_stage_gate_and_partial_status(tmp_path):
    record = {stage: {'rel_l2': 0.0, 'iou': 1.0} for stage in
              ['cond_512', 'cond_1024', 'ss_flow', 'shape_flow_lr', 'shape_flow_hr', 'tex_flow', 'tex_decode']}
    record.update(ss_decode={'rel_l2': 0., 'occupancy_iou': 1.}, shape_upsample={'iou': 1.},
                  shape_decode={'subs_iou': [1.] * 4, 'fscore@0.001': 1., 'vertex_nn_mean_vox': 0.})
    validate_stages(record)
    for stage, key, bad in [('ss_flow', 'rel_l2', 0.5), ('tex_decode', 'iou', 0.5),
                            ('cond_512', 'rel_l2', float('nan')), ('shape_decode', 'subs_iou', [1.])]:
        changed = copy.deepcopy(record)
        changed[stage][key] = bad
        with pytest.raises(ValueError):
            validate_stages(changed)
    with pytest.raises(KeyError):
        validate_stages({})
    out = tmp_path / 'parity.json'
    save_results(out, {}, {'a': record}, ['a', 'b'])
    assert json.loads(out.read_text())['complete'] is False
    save_results(out, {}, {'a': record, 'b': record}, ['a', 'b'])
    assert json.loads(out.read_text())['complete'] is True


def test_final_asset_compares_geometry_and_texture():
    verts = torch.tensor([[0., 0., 0.], [0.001, 0., 0.], [0., 0.001, 0.]])
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    coords = torch.eye(3, dtype=torch.int32)
    attrs = torch.ones(3, 6)
    mesh = SimpleNamespace(vertices=verts.to(DEVICE), faces=faces.to(DEVICE), attrs=attrs.to(DEVICE),
                           coords=coords.to(DEVICE))
    geometry = {'vertices': verts, 'faces': faces}
    ref = {'shape_decode': {'out': [[geometry]]}, 'final_mesh': geometry, 'final_tex': {'coords': coords, 'attrs': attrs}}
    comparison = metrics.final_asset(mesh, ref)
    validate_asset(comparison)
    for group, key in [('geometry', 'fscore@0.005'), ('texture', 'iou')]:
        broken = copy.deepcopy(comparison)
        broken[group][key] = 0
        with pytest.raises(ValueError):
            validate_asset(broken)


def test_benchmark_keeps_all_timings_then_fails_bad_assets(tmp_path, monkeypatch):
    from PIL import Image
    import run_bench
    image_dir, refs, output = (tmp_path / name for name in ('images', 'refs', 'out'))
    image_dir.mkdir()
    refs.mkdir()
    verts = torch.tensor([[0., 0., 0.], [0.001, 0., 0.], [0., 0.001, 0.]])
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32)
    mesh = SimpleNamespace(vertices=verts, faces=faces, attrs=torch.ones(3, 6), coords=torch.eye(3).int())
    different_mesh = {'vertices': verts + 1, 'faces': faces}
    for name in ('first', 'second'):
        Image.new('RGBA', (2, 2)).save(image_dir / f'{name}.png')
        torch.save({'shape_decode': {'out': [[different_mesh]]}, 'final_tex': {'coords': mesh.coords, 'attrs': mesh.attrs}},
                   refs / f'record_{name}_s0.pt')
    pipe = SimpleNamespace(preprocess_image=lambda image: image, run=lambda *args, **kwargs: [mesh])
    monkeypatch.setattr(harness, 'load_pipeline', lambda *args, **kwargs: pipe)
    monkeypatch.setattr(harness, 'instrument', lambda *args: None)
    monkeypatch.setattr(sys, 'argv', ['run_bench.py', '--impl', 'port', '--device', 'cpu', '--no-warmup',
                                      '--image-dir', str(image_dir), '--image-offset', '0', '--num-images', '2',
                                      '--repeats', '2', '--final-references', str(refs), '--out', str(output)])
    with pytest.raises(SystemExit, match='outside tolerance'):
        run_bench.main()
    rows = [json.loads(line) for line in (output / 'runs.jsonl').read_text().splitlines()]
    assert len(rows) == 4
    assert [r['final_asset_pass'] for r in rows if r['run'] == 1] == [False, False]
    assert all('final_asset' not in r for r in rows if r['run'] == 0)
