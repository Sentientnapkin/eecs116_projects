#!/usr/bin/env python3
"""Small-matrix synthetic calibration for shared metric-depth scale uncertainty."""
import json
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parent/'correlation_gate_evidence.json'

def check():
    # Three known metric depths, independent per-return feature noise, and one
    # shared zero-mean fractional calibration/scale error for the whole batch.
    z=np.array([2.0,3.0,5.0],dtype=np.float64)
    sigma_feature_frac=0.10
    D=np.diag((sigma_feature_frac*z)**2)
    rng=np.random.default_rng(1162026)
    n=250_000
    out={"model":"R = diag(feature_variance) + sigma_scale_fraction^2 * z z^T",
         "depths_m":z.tolist(),"independent_feature_sigma_fraction":sigma_feature_frac,
         "linearization":"depth observation y = z * scale_parameter + independent_feature_noise + alpha*z; alpha is common to the batch"}
    for frac in (.05,.10):
        R=D+(frac**2)*np.outer(z,z)
        eig=np.linalg.eigvalsh(R)
        # Repeated observations of all three depth returns under one shared alpha.
        eps=rng.normal(size=(n,len(z)))*(sigma_feature_frac*z)[None,:]
        alpha=rng.normal(size=(n,1))*frac
        sample_cov=np.cov(eps+alpha*z[None,:],rowvar=False,bias=True)
        relerr=float(np.max(np.abs(sample_cov-R))/np.max(np.diag(R)))
        exact_info=float(z@np.linalg.solve(R,z))
        marginal_diag=np.diag(R)
        diag_only_info=float(np.sum(z*z/marginal_diag))
        feature_only_info=float(z@np.linalg.solve(D,z))
        out[f"scale_{int(frac*100)}pct"]={"covariance_m2":R.tolist(),"eigenvalues_m2":eig.tolist(),
            "off_diagonal_m2":R[np.triu_indices(3,1)].tolist(),
            "sample_covariance_relative_max_error":relerr,
            "scale_direction_information_exact_shared_R":exact_info,
            "scale_direction_information_marginal_variances_as_independent":diag_only_info,
            "scale_direction_information_ignoring_shared_scale":feature_only_info,
            "information_overstatement_factor_if_scale_ignored":feature_only_info/exact_info,
            "information_overstatement_factor_if_only_diagonal_marginals_used":diag_only_info/exact_info}
        assert eig.min()>0 and relerr<0.015
        assert exact_info < diag_only_info < feature_only_info
    out["conclusion"]=("The physically shared scale produces rank-1 off-diagonal covariance. "
                       "Keeping only marginal variances still overstates scale-direction information; "
                       "the existing per-feature independent update cannot be called correlation-aware.")
    OUT.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(json.dumps(out,indent=2,sort_keys=True))
    return out

if __name__=='__main__': check()
