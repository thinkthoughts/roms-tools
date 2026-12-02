`compute_cs` now uses cancellation-resistant `sinh` and `expm1` formulas for small nonzero stretching parameters.
* The alternative expressions evaluate the same Shchepetkin–McWilliams stretching steps and avoid precision loss near zero; new tests compare with 50-digit reference values.
* For some small positive parameters the resulting `Cs_r` and `Cs_w` values change from earlier versions; zero-limit handling and ordinary Grid defaults are retained from RT-4.
