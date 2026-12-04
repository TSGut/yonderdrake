# Conventions and normalizations

These definitions hold for the whole library.

(time-memory-terminology)=
The {ref}`time-memory glossary <time-memory-glossary>` defines the terms of
the time pages.

## Notation

- $\alpha$ is a fractional time order, $0<\alpha<1$.
- $s$ is a fractional power of the Laplacian, $0<s<1$.
- $d$ is the spatial dimension.
- $(-\Delta)^s$ is always written together with its realization, because the
  spectral, zero-exterior Riesz, regional, and periodic Fourier operators
  are different operators.

Both $\alpha$ and $s$ are fixed at construction and lie in the open unit
interval.

## Boundary terminology

| Term | Meaning |
| --- | --- |
| Spectral | A fractional power of the Laplacian with homogeneous Dirichlet or natural Neumann conditions ({doc}`spectral-laplacian`). |
| Zero-exterior Riesz | A whole-space integral applied after extending the interior function by zero, also called the restricted fractional Laplacian ({doc}`riesz-laplacian`). |
| Regional | The Riesz kernel integrated over the domain only, with an insulated (Neumann) or zero-trace boundary ({doc}`regional-laplacian`). |
| Periodic Fourier | A Fourier-series multiplier on a uniform flat periodic cell ({doc}`periodic-laplacian`). |

## Fourier transform

For integrable $u:\mathbb R^d\to\mathbb C$,

$$
\widehat u(\xi)=\int_{\mathbb R^d}e^{-i x\cdot\xi}u(x)\,dx,
\qquad
u(x)=\frac{1}{(2\pi)^d}
      \int_{\mathbb R^d}e^{i x\cdot\xi}\widehat u(\xi)\,d\xi ,
$$

so the whole-space fractional Laplacian has multiplier

$$
\widehat{(-\Delta)^s u}(\xi)=|\xi|^{2s}\widehat u(\xi).
$$

On a periodic box of lengths $L_j$, the continuous frequencies become
$2\pi k_j/L_j$. `PeriodicFractionalLaplacian` applies the corresponding
discrete Fourier multiplier to the unique periodic nodal values and assigns
zero to the constant mode.

## Riesz normalization

Consistency with that multiplier fixes

$$
C_{d,s}
=\frac{4^s\Gamma(d/2+s)}
       {\pi^{d/2}|\Gamma(-s)|}
=\frac{2^{2s}s\Gamma(d/2+s)}
       {\pi^{d/2}\Gamma(1-s)},
\qquad
C_{2,s}=\frac{2^{2s}s\Gamma(1+s)}{\pi\Gamma(1-s)} .
$$

All Riesz backends share this constant.

## Finite-element action

The Riesz implementation assembles the Galerkin action against every
finite-element test function $v$,

$$
\langle v,Lu\rangle=\int_\Omega v(x)Lu(x)\,dx .
$$

The dense, matrix-free, and H-matrix backends all compute this action. The
continuous operator is symmetric, so
$\langle v,Lu\rangle=\langle u,Lv\rangle$. The backends do not symmetrize
the discrete action. Its asymmetry comes from the quadrature error and
decreases as the quadrature is refined.

## Numerical precision and requested accuracy

Every method computes its quadrature rates and weights in 64-bit
floating-point arithmetic (`float64`).

The spectral operator raises a `sinc_truncation_target` below `float64`
precision to machine epsilon and emits a warning. A target that needs more
than 100,000 sinc nodes raises an error.
