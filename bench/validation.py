"""Per-image release tolerances for the 1024 cascade. See README for their scope."""
import math

# Bounds include the historical A100 and TPU stage-replay measurements.
MAX_REL_L2 = {
    'cond_512': 0.005, 'cond_1024': 0.005, 'ss_flow': 0.30,
    'shape_flow_lr': 0.17, 'shape_flow_hr': 0.19, 'tex_flow': 0.04,
    'ss_decode': 0.002, 'tex_decode': 0.015,
}


def bounded(metrics, key, low, high):
    value = metrics.get(key)
    if not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{key}={value!r} outside [{low}, {high}]')


def validate_stages(stages):
    # Check every measured numeric value, including diagnostics outside the acceptance bounds.
    def finite(value):
        if isinstance(value, dict):
            for child in value.values():
                finite(child)
        elif isinstance(value, (tuple, list)):
            for child in value:
                finite(child)
        elif isinstance(value, float) and not math.isfinite(value):
            raise ValueError('non-finite parity measurement')
    finite(stages)
    for stage, maximum in MAX_REL_L2.items():
        bounded(stages[stage], 'rel_l2', 0, maximum)
    for stage in ('shape_flow_lr', 'shape_flow_hr', 'tex_flow', 'tex_decode'):
        bounded(stages[stage], 'iou', 1, 1)
    bounded(stages['ss_decode'], 'occupancy_iou', 0.998, 1)
    bounded(stages['shape_upsample'], 'iou', 0.98, 1)
    mesh = stages['shape_decode']
    bounded(mesh, 'vertex_nn_mean_vox', 0, 0.035)
    bounded(mesh, 'fscore@0.001', 0.998, 1)
    levels = mesh['subs_iou']
    if len(levels) != 4 or not all(0.995 <= v <= 1 for v in levels):
        raise ValueError(f'invalid subdivision IoUs: {levels}')


def validate_asset(metrics):
    # Provisional quality bounds for free-running pairs; independent of stage-replay bounds.
    bounded(metrics['geometry'], 'fscore@0.005', 0.90, 1)
    bounded(metrics['texture'], 'iou', 0.10, 1)
    bounded(metrics['texture'], 'rel_l2', 0, 0.30)
