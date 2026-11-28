# Parameter-uniform max-norm errors

Each entry is the largest max-norm nodal error over all parameter values tested for that N.

### ODE1: Boundary layer at x = 0

$$-\varepsilon u'' - 2u' = 0,\quad u(0)=1,\ u(1)=0$$

| mesh | scheme | N=16 | N=32 | N=64 | N=128 | N=256 | N=512 | N=1024 |
|---|---|---|---|---|---|---|---|---|
| bakhvalov | central | 1.84e-02 | 4.60e-03 | 1.14e-03 | 2.84e-04 | 7.07e-05 | 1.75e-05 | 4.34e-06 |
| bakhvalov | upwind | 1.26e-01 | 6.59e-02 | 3.28e-02 | 1.62e-02 | 7.99e-03 | 3.96e-03 | 1.97e-03 |
| shishkin | central | 1.69e-02 | 6.33e-03 | 2.24e-03 | 7.44e-04 | 2.40e-04 | 7.53e-05 | 2.31e-05 |
| shishkin | upwind | 1.08e-01 | 6.91e-02 | 4.37e-02 | 2.63e-02 | 1.54e-02 | 8.79e-03 | 4.93e-03 |
| uniform | central | 3.91e+05 | 9.77e+04 | 2.44e+04 | 6.10e+03 | 1.53e+03 | 3.81e+02 | 9.54e+01 |
| uniform | upwind | 7.41e-02 | 1.36e-01 | 1.98e-01 | 1.81e-01 | 1.13e-01 | 1.84e-01 | 1.97e-01 |

### ODE2: Boundary layers at x = 0 and x = 1

$$-\varepsilon u'' + 2(2x-1)u' + 4u = 0,\quad u(0)=u(1)=1$$

| mesh | scheme | N=16 | N=32 | N=64 | N=128 | N=256 | N=512 | N=1024 |
|---|---|---|---|---|---|---|---|---|
| bakhvalov | central | 3.78e-02 | 9.25e-03 | 2.29e-03 | 5.69e-04 | 1.41e-04 | 3.51e-05 | 8.71e-06 |
| bakhvalov | upwind | 2.18e-01 | 1.26e-01 | 6.58e-02 | 3.28e-02 | 1.62e-02 | 7.99e-03 | 3.96e-03 |
| shishkin | central | 3.76e-02 | 1.47e-02 | 5.82e-03 | 2.08e-03 | 7.05e-04 | 2.30e-04 | 7.28e-05 |
| shishkin | upwind | 1.54e-01 | 1.06e-01 | 6.89e-02 | 4.36e-02 | 2.63e-02 | 1.54e-02 | 8.79e-03 |
| uniform | central | 8.75e-01 | 9.37e-01 | 9.69e-01 | 9.84e-01 | 9.92e-01 | 9.96e-01 | 9.98e-01 |
| uniform | upwind | 7.41e-02 | 1.36e-01 | 1.96e-01 | 1.78e-01 | 1.13e-01 | 1.84e-01 | 1.97e-01 |

### ODE3: Interior (turning-point) layer at x = 1/2

$$-\varepsilon u'' - (x-\tfrac12)u' = 0,\quad u(0)=1,\ u(1)=0$$

| mesh | scheme | N=16 | N=32 | N=64 | N=128 | N=256 | N=512 | N=1024 |
|---|---|---|---|---|---|---|---|---|
| bakhvalov | central | 4.15e-02 | 5.75e-03 | 1.40e-03 | 3.47e-04 | 8.69e-05 | 2.17e-05 | 5.43e-06 |
| bakhvalov | upwind | 8.30e-02 | 4.29e-02 | 2.22e-02 | 1.14e-02 | 5.81e-03 | 2.93e-03 | 1.47e-03 |
| shishkin | central | 3.71e-02 | 1.56e-02 | 5.97e-03 | 2.12e-03 | 7.21e-04 | 2.35e-04 | 7.43e-05 |
| shishkin | upwind | 5.40e-02 | 4.12e-02 | 2.87e-02 | 1.85e-02 | 1.14e-02 | 6.71e-03 | 3.85e-03 |
| uniform | central | 2.91e+04 | 6.04e+03 | 1.29e+03 | 2.81e+02 | 6.22e+01 | 1.39e+01 | 3.10e+00 |
| uniform | upwind | 6.91e-02 | 4.97e-02 | 6.96e-02 | 5.92e-02 | 6.14e-02 | 6.94e-02 | 4.91e-02 |

### poisson_peak: Poisson: Gaussian peak at the centre

$$-\Delta u = f,\quad u = e^{-\alpha((x-\frac12)^2+(y-\frac12)^2)}$$

| mesh | scheme | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|
| bakhvalov | central | 2.21e-01 | 4.14e-02 | 1.05e-02 | 2.64e-03 | 6.60e-04 |
| shishkin | central | 4.55e-01 | 1.42e-01 | 4.98e-02 | 1.72e-02 | 5.79e-03 |
| uniform | central | 9.28e+01 | 2.67e+01 | 3.63e+00 | 1.90e-01 | 4.00e-02 |

### poisson_corner: Poisson: steep peak near the corner (0, 0)

$$-\Delta u = f,\quad u = 2e\alpha\,x(1-x)\,y(1-y)\,e^{-\alpha(x^2+y^2)}$$

| mesh | scheme | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|
| bakhvalov | central | 6.13e-02 | 1.60e-02 | 3.98e-03 | 1.00e-03 | 2.50e-04 |
| shishkin | central | 2.27e-01 | 7.72e-02 | 2.99e-02 | 1.02e-02 | 3.32e-03 |
| uniform | central | 1.83e-01 | 3.93e-02 | 6.49e-01 | 2.34e-01 | 5.75e-02 |

### cd_left: Convection-diffusion: boundary layer along x = 0

$$-\varepsilon\Delta u - 2u_x = f,\quad u = U_1(x)\sin(\pi y)$$

| mesh | scheme | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|
| bakhvalov | central | 1.77e-02 | 4.39e-03 | 1.09e-03 | 2.68e-04 | 6.52e-05 |
| bakhvalov | upwind | 1.25e-01 | 6.56e-02 | 3.27e-02 | 1.62e-02 | 7.98e-03 |
| shishkin | central | 1.69e-02 | 6.33e-03 | 2.24e-03 | 7.44e-04 | 2.40e-04 |
| shishkin | upwind | 1.08e-01 | 6.91e-02 | 4.37e-02 | 2.63e-02 | 1.54e-02 |
| uniform | central | 3.83e+03 | 9.72e+02 | 2.44e+02 | 6.10e+01 | 1.53e+01 |
| uniform | upwind | 7.38e-02 | 1.36e-01 | 1.98e-01 | 1.81e-01 | 1.13e-01 |

### cd_interior: Convection-diffusion: interior layer along x = 1/2

$$-\varepsilon\Delta u - (x-\tfrac12)u_x = f,\quad u = U_3(x)\sin(\pi y)$$

| mesh | scheme | N=16 | N=32 | N=64 | N=128 | N=256 |
|---|---|---|---|---|---|---|
| bakhvalov | central | 4.06e-02 | 5.73e-03 | 1.40e-03 | 3.47e-04 | 8.69e-05 |
| bakhvalov | upwind | 8.13e-02 | 4.27e-02 | 2.22e-02 | 1.14e-02 | 5.81e-03 |
| shishkin | central | 3.70e-02 | 1.56e-02 | 5.97e-03 | 2.12e-03 | 7.21e-04 |
| shishkin | upwind | 5.40e-02 | 4.12e-02 | 2.87e-02 | 1.85e-02 | 1.14e-02 |
| uniform | central | 2.86e+02 | 5.99e+01 | 1.27e+01 | 2.71e+00 | 5.75e-01 |
| uniform | upwind | 6.86e-02 | 4.94e-02 | 6.95e-02 | 5.92e-02 | 6.14e-02 |
