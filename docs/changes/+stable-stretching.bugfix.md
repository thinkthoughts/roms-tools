`compute_cs` now evaluates the Shchepetkin–McWilliams stretching curves with `sinh` and `expm1` forms for all positive stretching parameters, avoiding cancellation near zero; previously `Cs_r` and `Cs_w` could be NaN for `theta_s` below about 2e-8 or inaccurate for small positive `theta_s` and `theta_b`.
* Grids made with the default and other ordinary parameters retain their numerical results at the stored precision.
* Regenerate grids and associated forcing created with very small positive stretching parameters (approximately `theta_s` below 3e-5 or `theta_b` below 1e-10); loading an older grid with explicit stretching parameters may now report inconsistent stored coordinates.
* The behavior at exactly zero and the ordinary Grid defaults are unchanged.
