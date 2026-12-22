"""Reference implementation for the inverse problem of division mechanisms
in growth--fragmentation equations.

Modules
-------
reference_model : closed-form q = 2 reference model and Mellin transforms
kernels         : admissible self-similar fragmentation kernels
numerics        : spectral cutoff, nonlinear Tikhonov damping, discrete Mellin inversion
"""

__all__ = ["reference_model", "kernels", "numerics"]
__version__ = "1.0.0"