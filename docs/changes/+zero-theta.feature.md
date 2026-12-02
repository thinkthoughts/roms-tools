`Grid` and `compute_cs` now support `theta_s = 0` and `theta_b = 0`, matching the zero-limit branches in UCLA-ROMS `CSF`.
* `theta_s = 0` gives `-sigma**2`; `theta_b = 0` leaves the bottom-refinement step unchanged (Shchepetkin and McWilliams, 2009).
* Previously, explicit zeros passed to `Grid` were silently replaced by the defaults (5.0 and 2.0); the stored stretching coordinates now reflect the requested values.
