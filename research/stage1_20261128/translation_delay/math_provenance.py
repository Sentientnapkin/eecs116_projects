"""Small standalone geometry/provenance gate for translation-delay work."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = Path('/data/backups/rganapa/Sebastian/tmp/stage1_relative_translation.c')
BASELINE = Path('/data/backups/rganapa/Sebastian/gen3/agents/anchors/builds/snace6e1/solution.wasm')
EXPECTED_SOURCE = '8e946e63bf7c9e008bf3e3e68d43978bbada3041c24c3f02d067074e43df8537'
EXPECTED_BASELINE = '1a169f28916acd813f86a7b526efb8e8b646b3dda73e48cba51b12845c69b1b8'


def skew(v):
    x, y, z = v
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


def exp_so3(w):
    a = np.linalg.norm(w)
    k = skew(w)
    if a < 1e-8:
        return np.eye(3) + k + .5 * k @ k
    return np.eye(3) + np.sin(a) / a * k + (1 - np.cos(a)) / (a*a) * k @ k


def residual(Ra, pa, pb, z):
    return z - Ra.T @ (pb - pa)


def jacobian_gate():
    """Check h=Ra.T(pb-pa), right perturbation for Ra; endpoint b is position-only."""
    rng = np.random.default_rng(116)
    maximum = 0.
    for _ in range(64):
        Ra = exp_so3(rng.normal(size=3))
        pa, pb = rng.normal(size=(2, 3))
        h = Ra.T @ (pb - pa)
        # Column order: dtheta_a, dp_a, dp_b.
        analytic = np.hstack((skew(h), -Ra.T, Ra.T))
        z = rng.normal(size=3)
        eps = 1e-6
        numeric = np.zeros((3, 9))
        for j in range(9):
            e = np.eye(3)[j % 3] * eps
            Rap, Ram, pap, pam, pbp, pbm = Ra, Ra, pa, pa, pb, pb
            if j < 3:
                Rap, Ram = Ra @ exp_so3(e), Ra @ exp_so3(-e)
            elif j < 6:
                pap, pam = pa + e, pa - e
            else:
                pbp, pbm = pb + e, pb - e
            rp = residual(Rap, pap, pbp, z)
            rm = residual(Ram, pam, pbm, z)
            numeric[:, j] = (rp - rm) / (2 * eps)
        maximum = max(maximum, float(np.max(np.abs(numeric - -analytic))))
    return {
        'samples': 64,
        'max_abs_error': maximum,
        'measurement': 'z = R_reference.T @ (p_current - p_reference)',
        'state_columns': ['reference_right_dtheta', 'reference_dp_world', 'current_dp_world'],
        'residual_convention': 'z - h; Jacobian is -dh/dstate',
        'current_orientation_column': 'zero; translation measurement does not depend on current orientation',
    }


def main():
    sh = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    bh = hashlib.sha256(BASELINE.read_bytes()).hexdigest()
    report = {
        'jacobian': jacobian_gate(),
        'source': {'path': str(SOURCE), 'sha256': sh, 'matches_expected': sh == EXPECTED_SOURCE},
        'baseline': {'path': str(BASELINE), 'sha256': bh, 'matches_expected': bh == EXPECTED_BASELINE},
        'existing_retention': {
            'baseline_MAX_CLONES': 8,
            'anchor_AN_ACE': 1,
            'clone_spacing_nominal': '4 frames, dynamically 4 or 6 frames via depth policy',
            'delivery_proof_required': 'both exact raw-frame IDs still present as filter clones at delivery',
        },
        'off_identity_required': 'OR=0 built artifact must byte-match fixed baseline before any experiment',
        'ground_truth': 'labels used only by local diagnostic and measurement synthesis',
    }
    print(json.dumps(report, indent=2))
    if report['jacobian']['max_abs_error'] > 2e-8 or not report['source']['matches_expected'] or not report['baseline']['matches_expected']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
