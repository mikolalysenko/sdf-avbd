# General Signed-Distance Continuum Physics: Specification & GPU AVBD Solver Architecture

This document is the complete, self-contained specification for building **`./sdf-sim`** and its companion **live WebGPU browser visualizer**: a fast, scalable, **100% GPU-resident** 3D continuum & articulated physics engine whose native geometric representation is an arbitrary composable signed-distance field (SDF) coupled to smooth rest-space material maps and signed holonomic/unilateral constraints, scaling from precision horological mechanisms up to **100,000+ moving non-convex SDF bodies** per step.

The goal is **not** another rigid-body primitive engine with hardcoded `(sphere, box, capsule, ellipsoid)` collision pairs, hardcoded composite joints, or CPU-side broadphase/solver loops. Standard primitives and standard joints are supported cleanly as thin elements of one unified algebra:
1. **Geometry**: A 14-operator composable SDF DAG (primitives, rigid/parametric transforms, exact/rounded/smooth booleans, thin shells, extrusions, revolutions, polar arrays, and compiled analytic implicit expressions `expr` with non-unit $\lVert\nabla f\rVert$).
2. **Kinematics & Elasticity**: Every dynamic or prescribed body moves by $\mathbf{x}(\mathbf{X}, t) = \mathbf{c}(t) + \mathbf{R}(t)\,\boldsymbol{\Phi}(\mathbf{X}, \mathbf{s}(t))$, unifying rigid motion ($\mathbf{s}=\varnothing$), volume-preserving global squash/stretch (`exp_diag`), localized nonlinear bulges (`bump`), travelling surface waves (`trig`), parametric CSG (`coord_offset` / `expr`), Neo-Hookean continuum elasticity, and modal springs.
3. **100% GPU-Resident Solver (Primal AVBD + Articulated Chain Condensation)**: Every contact, joint, limit, motor, cable, and coordinate linkage is solved directly on the GPU via **Augmented Vertex Block Descent (AVBD)** (colored per-body $(6+m)\times(6+m)$ register block-Cholesky primal solves + parallel dual multiplier/stiffness updates), paired with GPU parallel tridiagonal / tree mobility condensation for long hard articulated chains.

---

## 1. Command-Line & Live WebGPU Demo Contract

### 1.1 Native CLI Runner (`./sdf-sim`)

Build an executable `./sdf-sim` at the repository root:

```sh
./sdf-sim INPUT.json OUTPUT_STEM
```

- Reads `INPUT.json` (`format: "sdp-scenario-2"`, expanding any `"generator": "grid_3d"` blocks deterministically).
- Runs **entirely on native WebGPU compute** (e.g. Node.js + native Dawn `webgpu`, or Rust + `wgpu` native Metal/Vulkan backend — **never** spawning a headless browser per CLI run, and **never** reading back contacts or running broadphase/solver passes on the CPU).
- **Island sleeping MUST be OFF by default in `./sdf-sim`** so every benchmark scenario measures honest, full-population GPU throughput across the entire run and records `stats.step_ms_nosleep_p50` (as well as `step_ms_p50` and `step_ms_p95`).
- Simulates over $t \in [0, T]$ (`T = duration`) at nominal step `dt`, sampling frames at uniform interval $\Delta t_{\text{out}} = 1 / \text{output\_hz}$ ($N_{\text{frames}} = \lfloor T \cdot \text{output\_hz} + 0.5 \rfloor + 1$, including $t = 0$).
- Writes either:
  - `OUTPUT_STEM.json` (`format: "sdp-trajectory-1"`, convenient for small scenes), **or**
  - `OUTPUT_STEM.json` + `OUTPUT_STEM.bin` (`format: "sdp-trajectory-bin-1"`, streaming raw little-endian `float32`/`float64` frames directly to disk — **required** for $10{,}000\text{--}100{,}000+$ body scenes so file serialization takes milliseconds instead of gigabytes of ASCII JSON).
- `./run.sh ./sdf-sim ./results` executes all 14 official scenarios in `scenarios/*.json`, and `verify.py` verifies SHA-256 scenario integrity plus every physical, conservation, anti-tunneling, penetration, settling, and `step_ms_nosleep_p50` gate.

### 1.2 Shared-Kernel Live WebGPU Browser Demo

Alongside `./sdf-sim`, provide a live **WebGPU browser visualizer & demo** served over HTTP (`npm start` or `./serve.sh`, honoring `PORT` and `HOST` environment variables):
- **Single shared WebGPU/WGSL core**: The browser demo and `./sdf-sim` must execute the **exact same** compiled WGSL SDF shaders, inverse material maps $\boldsymbol{\Phi}^{-1}$, GPU broadphase, GPU narrowphase, and GPU AVBD solver.
- **Direct SDF raymarching**: Render bodies on the GPU by sphere-tracing their exact deformed world SDFs $f_{\text{world}}(\mathbf{p}, t)$ inside per-instance world AABB proxies (using instanced rendering so even `13_gyroid_blocks_16k` and `14_gyroid_stack_100k` render smoothly at interactive frame rates!).
- **Inspection & review controls**:
  - Scene selector loading all 14 `scenarios/*.json` scenes (plus drag-and-drop / file-open for custom JSON scenes).
  - Sensible initial camera framing that fills the viewport cleanly on load, orbit / pan / zoom controls, and named detail presets (e.g. V-thread engagement cutaway/close-up, Graham escapement lips, car suspension follow-cam, bulging cartoon eyes & paddle, 100k Gyroid-brick impact zone).
  - **Play / Pause / Single-Step / Reset**, simulation speed selector, live HUD (simulation clock, GPU step `ms`, active pairs/contacts, deepest overlap, total energy), toggleable **contact witness + normal + joint/spring overlays**, and a `/build.json` git-revision badge offering one-click reload when a new commit lands.

---

## 2. Continuum Physical Model

### 2.1 Reference Domain, Material Map, and Generalized State

Each body $b$ occupies a bounded reference solid $\Omega_0 = \{\mathbf{X} \in \mathbb{R}^3 : f_0(\mathbf{X}, \mathbf{s}, t) \le 0\}$ with uniform reference density $\rho_0 > 0$ (given by `density` or `mass` $/ \operatorname{vol}(\Omega_0|_{t=0,\mathbf{s}_0})$).

Its generalized configuration and velocity are:
$$\mathbf{q} = (\mathbf{c}, q, \mathbf{s}) \in \mathbb{R}^3 \times S^3 \times \mathbb{R}^m, \qquad \mathbf{v}_q = (\mathbf{v}, \boldsymbol{\omega}, \dot{\mathbf{s}}) \in \mathbb{R}^{6+m},$$
where:
- $\mathbf{c} \in \mathbb{R}^3$ is the frame origin in world coordinates and $\mathbf{v} = \dot{\mathbf{c}} \in \mathbb{R}^3$ is its world linear velocity.
- $q = [w, x, y, z]$ is the unit quaternion ($\lVert q\rVert = 1$) mapping body-local vectors to world vectors via $\mathbf{R}(q) \in SO(3)$, and $\boldsymbol{\omega} \in \mathbb{R}^3$ is the **world-frame** angular velocity ($\dot{\mathbf{R}} = [\boldsymbol{\omega}]_\times \mathbf{R}$).
- $\mathbf{s} \in \mathbb{R}^m$ ($m \ge 0$) are generalized coordinates with rates $\dot{\mathbf{s}} \in \mathbb{R}^m$, partitioned into `"driven"` (prescribed trajectory) and `"free"` (solved by dynamics).

A material point $\mathbf{X} \in \Omega_0$ maps to body-local position $\mathbf{Y} = \boldsymbol{\Phi}(\mathbf{X}, \mathbf{s})$ and world position $\mathbf{x}(\mathbf{X}, t)$:
$$\boldsymbol{\Phi}(\mathbf{X}, \mathbf{s}) = \mathbf{A}_{\text{exp}}(\mathbf{s})\,\mathbf{X} + \sum_{k \in \mathcal{L}} s_k\,\mathbf{u}_k(\mathbf{X}), \qquad \mathbf{x}(\mathbf{X}, t) = \mathbf{c}(t) + \mathbf{R}(t)\,\boldsymbol{\Phi}(\mathbf{X}, \mathbf{s}(t)),$$
where $\mathbf{A}_{\text{exp}}(\mathbf{s}) = \operatorname{diag}\!\big(\exp(\textstyle\sum_{k \in \mathcal{E}} s_k \mathbf{g}_k)\big)$ combines all `"exp_diag"` modes multiplicatively (exact volume preservation $\det\mathbf{A}_{\text{exp}} \equiv 1$ whenever $g_{kx}+g_{ky}+g_{kz}=0$), and each `"linear"` mode $k \in \mathcal{L}$ adds $s_k\,\mathbf{u}_k(\mathbf{X})$ (sum of polynomial, compact $C^2$ cubic-bump $(1 - r^2/\rho^2)_+^3$, or trigonometric $\sin/\cos(\mathbf{k}\cdot\mathbf{X} + \varphi)$ terms).

The deformation gradient $\mathbf{F}$ and mode sensitivity Jacobian $\mathbf{U}$ ($3 \times m$, column $k$ is $\partial \boldsymbol{\Phi}/\partial s_k$) are:
$$\mathbf{F}(\mathbf{X}, \mathbf{s}) = \frac{\partial \boldsymbol{\Phi}}{\partial \mathbf{X}}(\mathbf{X}, \mathbf{s}) = \mathbf{A}_{\text{exp}}(\mathbf{s}) + \sum_{k \in \mathcal{L}} s_k \frac{\partial \mathbf{u}_k}{\partial \mathbf{X}}(\mathbf{X}), \qquad \mathbf{U}_{:,k}(\mathbf{X}, \mathbf{s}) = \begin{cases} \operatorname{diag}(\mathbf{g}_k)\,\mathbf{A}_{\text{exp}}(\mathbf{s})\,\mathbf{X}, & k \in \mathcal{E}, \\ \mathbf{u}_k(\mathbf{X}), & k \in \mathcal{L}. \end{cases}$$

World material-point velocity is linear in $\mathbf{v}_q = (\mathbf{v}, \boldsymbol{\omega}, \dot{\mathbf{s}})$:
$$\dot{\mathbf{x}}(\mathbf{X}, t) = \mathbf{v} + \boldsymbol{\omega} \times \big(\mathbf{R}\boldsymbol{\Phi}(\mathbf{X}, \mathbf{s})\big) + \mathbf{R}\,\mathbf{U}(\mathbf{X}, \mathbf{s})\,\dot{\mathbf{s}} = \mathbf{J}_{\text{pt}}(\mathbf{X}, \mathbf{q})\,\mathbf{v}_q,$$
$$\mathbf{J}_{\text{pt}}(\mathbf{X}, \mathbf{q}) = \Big[\;\mathbf{I}_3 \;\;\Big|\;\; -[\mathbf{R}\boldsymbol{\Phi}(\mathbf{X}, \mathbf{s})]_\times \;\;\Big|\;\; \mathbf{R}\,\mathbf{U}(\mathbf{X}, \mathbf{s})\;\Big] \in \mathbb{R}^{3 \times (6+m)}.$$

### 2.2 Pullback Deformed SDF, Slope Normalization, and Parametric Boundary Velocity

At world point $\mathbf{p} \in \mathbb{R}^3$, let $\mathbf{Y} = \mathbf{R}^T(\mathbf{p} - \mathbf{c})$ and let $\mathbf{X} = \boldsymbol{\Phi}^{-1}(\mathbf{Y}, \mathbf{s})$ be its rest-space preimage ($\mathbf{X} = \mathbf{A}_{\text{exp}}(\mathbf{s})^{-1}\mathbf{Y}$ when $\mathcal{L} = \varnothing$, or 4–6 damped Newton iterations $\mathbf{X} \leftarrow \mathbf{X} - \alpha\mathbf{F}^{-1}(\boldsymbol{\Phi}(\mathbf{X},\mathbf{s}) - \mathbf{Y})$ when $\mathcal{L} \ne \varnothing$).

The world implicit field and its exact world spatial gradient are:
$$f_{\text{world}}(\mathbf{p}, t) = f_0\big(\mathbf{X}, \mathbf{s}(t), t\big), \qquad \nabla_{\mathbf{p}} f_{\text{world}}(\mathbf{p}, t) = \mathbf{R}\,\mathbf{F}(\mathbf{X}, \mathbf{s})^{-T}\,\nabla_{\mathbf{X}} f_0(\mathbf{X}, \mathbf{s}, t).$$

#### Slope Normalization (Non-Eikonal Fields)
General `expr` shapes, `smooth_union` blends, and deformed pullbacks ($\mathbf{F} \ne \mathbf{I}$) have $\lVert\nabla_{\mathbf{p}} f_{\text{world}}\rVert \ne 1$. First-order signed Euclidean distance is the slope-normalized field:
$$\tilde{d}(\mathbf{p}, t) = \frac{f_{\text{world}}(\mathbf{p}, t)}{\max\!\big(\lVert\nabla_{\mathbf{p}} f_{\text{world}}(\mathbf{p}, t)\rVert,\ \epsilon_g\big)}.$$
For colliding pair $(A, B)$, at a balanced contact witness $\mathbf{p}^*$ with $a = \lVert\nabla f_A(\mathbf{p}^*)\rVert, b = \lVert\nabla f_B(\mathbf{p}^*)\rVert$:
$$\sigma = \frac{2 a b}{a + b}, \qquad g_{AB}(\mathbf{p}^*) = \tilde{d}_A(\mathbf{p}^*) + \tilde{d}_B(\mathbf{p}^*) \approx \frac{f_A(\mathbf{p}^*) + f_B(\mathbf{p}^*)}{\sigma}, \qquad \mathbf{n}_{B\to A} = \operatorname{normalize}\!\left(\frac{\nabla f_B(\mathbf{p}^*)}{b} - \frac{\nabla f_A(\mathbf{p}^*)}{a}\right).$$

#### Parametric Surface Rate (Moving CSG Cuts & Time-Varying `expr`)
When $f_0(\mathbf{X}, \mathbf{s}, t)$ depends explicitly on $\mathbf{s}$ or $t$ (e.g. `transform.coord_offset` sliding the CSG hole in `08_portable_hole_and_wave`), differentiating $f_{\text{world}}(\mathbf{p}(t), t) = 0$ adds the explicit boundary normal rate along outward unit normal $\hat{\mathbf{n}}_{\text{out}} = \nabla_{\mathbf{p}} f_{\text{world}} / \lVert\nabla_{\mathbf{p}} f_{\text{world}}\rVert$:
$$v_{n,\text{param}}(\mathbf{X}) = -\frac{\frac{\partial f_0}{\partial t} + \sum_{k \text{ driven}} \frac{\partial f_0}{\partial s_k}\dot{s}_k}{\lVert\nabla_{\mathbf{p}} f_{\text{world}}\rVert},$$
and $-\frac{\partial f_0 / \partial s_k}{\lVert\nabla_{\mathbf{p}} f_{\text{world}}\rVert}$ enters column $6+k$ for free coordinates $k$.

### 2.3 Coupled $(6+m)\times(6+m)$ Mass Matrix & Convective Forces

Integrating kinetic energy over $\Omega_0$ with fixed reference measure $\rho_0\,\mathrm{d}V_0$:
$$T(\mathbf{q}, \mathbf{v}_q) = \frac{1}{2}\mathbf{v}_q^T\,\mathbf{M}(\mathbf{q})\,\mathbf{v}_q, \qquad \mathbf{M}(\mathbf{q}) = \begin{bmatrix} m\,\mathbf{I}_3 & -m\,[\mathbf{r}_c]_\times & \mathbf{R}\mathbf{P}_s \\ m\,[\mathbf{r}_c]_\times & \mathbf{R}\mathbf{I}_{\text{body}}(\mathbf{s})\mathbf{R}^T & \mathbf{R}\mathbf{H}_s(\mathbf{s}) \\ \mathbf{P}_s^T\mathbf{R}^T & \mathbf{H}_s(\mathbf{s})^T\mathbf{R}^T & \mathbf{M}_{ss}(\mathbf{s}) \end{bmatrix},$$
where $\mathbf{Y} = \boldsymbol{\Phi}(\mathbf{X}, \mathbf{s})$, $\mathbf{r}_c = \frac{1}{m}\int_{\Omega_0}\rho_0\,\mathbf{R}\mathbf{Y}\,\mathrm{d}V_0$, and in body-local coordinates:
$$\mathbf{P}_s = \int_{\Omega_0}\rho_0\,\mathbf{U}\,\mathrm{d}V_0, \quad \mathbf{I}_{\text{body}}(\mathbf{s}) = \int_{\Omega_0}\rho_0\big(\lVert\mathbf{Y}\rVert^2\mathbf{I}_3 - \mathbf{Y}\mathbf{Y}^T\big)\mathrm{d}V_0, \quad (\mathbf{H}_s)_{:,k} = \int_{\Omega_0}\rho_0\big(\mathbf{Y}\times\mathbf{U}_{:,k}\big)\mathrm{d}V_0, \quad \mathbf{M}_{ss} = \int_{\Omega_0}\rho_0\,\mathbf{U}^T\mathbf{U}\,\mathrm{d}V_0.$$
- Note: $\mathbf{H}_s \ne \mathbf{0}$ couples internal angular momentum to body attitude ($\boldsymbol{\omega} = -\mathbf{I}_{\text{world}}^{-1}\mathbf{R}\mathbf{H}_s\dot{\mathbf{s}}$ when $\mathbf{L}=\mathbf{0}$, tested by `09_conservation_oracles` `swirl_ball`).
- Convective acceleration at $\dot{\mathbf{v}}_q = \mathbf{0}$ is $\mathbf{a}_{\text{conv}}(\mathbf{X}) = \boldsymbol{\omega}\times(\boldsymbol{\omega}\times\mathbf{R}\mathbf{Y}) + 2\boldsymbol{\omega}\times(\mathbf{R}\mathbf{U}\dot{\mathbf{s}}) + \mathbf{R}\sum_{j,k}\frac{\partial^2\boldsymbol{\Phi}}{\partial s_j\partial s_k}\dot{s}_j\dot{s}_k + \mathbf{R}\sum_{k\text{ driven}}\mathbf{U}_{:,k}\ddot{s}_k(t)$, giving Euler-Lagrange Coriolis generalized force $\mathbf{f}_{\text{cor}} = -\int_{\Omega_0}\rho_0\,\mathbf{J}_{\text{pt}}^T\mathbf{a}_{\text{conv}}\,\mathrm{d}V_0$.

### 2.4 Potential Energy & Friction

1. **Gravity**: $V_{\text{grav}}(\mathbf{q}) = -m\,\mathbf{g}_{\text{grav}}\cdot\mathbf{x}_{\text{com}}(\mathbf{q})$.
2. **Compressible Neo-Hookean Elasticity** (`material: {"E", "nu"}`, $\mu_L = \frac{E}{2(1+\nu)}$, $\lambda_L = \frac{E\nu}{(1+\nu)(1-2\nu)}$, $J = \det\mathbf{F} > 0$):
   $$V_{\text{NH}}(\mathbf{s}) = \int_{\Omega_0}\left[\frac{\mu_L}{2}\big(\lVert\mathbf{F}\rVert_F^2 - 3 - 2\ln J\big) + \frac{\lambda_L}{2}(\ln J)^2\right]\mathrm{d}V_0, \qquad \mathbf{P}(\mathbf{F}) = \mu_L(\mathbf{F} - \mathbf{F}^{-T}) + \lambda_L(\ln J)\mathbf{F}^{-T},$$
   $$f_{\text{NH},k}(\mathbf{s}) = -\frac{\partial V_{\text{NH}}}{\partial s_k} = -\int_{\Omega_0} \mathbf{P}(\mathbf{F}) : \frac{\partial \mathbf{F}}{\partial s_k}\,\mathrm{d}V_0.$$
3. **Coordinate Springs & Bounds**: Potential $\frac{1}{2}k_s(s_k - s_{k,0})^2$, viscous damping $-d_s\dot{s}_k$, and unilateral stops $s_k \in [s_{k,\min}, s_{k,\max}]$.
4. **Signorini Contact & Isotropic Maximum-Dissipation Coulomb Friction**:
   - Normal complementarity ($e = 0$ default): $0 \le \lambda_n \perp g_{AB}^+ \ge 0$.
   - Friction coefficient $\mu = \sqrt{\mu_A \mu_B}$ (if both $>0$, else $0$): $\boldsymbol{\lambda}_t \in \arg\min_{\lVert\boldsymbol{\beta}\rVert_2 \le \mu\lambda_n} \boldsymbol{\beta}^T \mathbf{v}_t^+$.

---

## 3. Required GPU Architecture: Primal AVBD + Scalable SDF Narrowphase

To handle both precision mechanisms (`04`, `05`, `07`, `10`) and **102,400+ moving non-convex SDF bodies** (`13`, `14`) at single- to low-double-digit milliseconds per step, **every stage of a simulation step must execute on the GPU without per-step CPU readback**.

### 3.1 Host-Device Execution Rules & Memory Layout
1. **Zero per-step CPU readback**: Encode the entire step (or `k` steps between output frames!) into WebGPU command buffers on the device. Never call `mapAsync` per step to finalize contacts or run a CPU solver. Read back compact counters asynchronously every 8–16 steps only to adapt grid-stride dispatch estimates or grow storage buffers (replaying cleanly from the start-of-step state if an atomic pair/contact counter overflows).
2. **2D dispatches & storage limits**: WebGPU limits `dispatchWorkgroups` to `65,535` per axis and defaults `maxStorageBufferBindingSize` to `128 MiB` in browsers:
   - Request `adapter.limits.maxStorageBufferBindingSize` and `maxBufferSize` in `requestDevice()`.
   - Always dispatch 1D-indexed kernels past 64k items using 2D workgroup grids `(min(groups, 65535), ceil(groups / 65535), 1)` or fixed-size grid-stride loops.
   - Split contact storage into a **compact hot record (`<= 64–80` bytes: witness point, packed normal, multipliers $\lambda_n, \boldsymbol{\lambda}_t$, penalty $k$, effective-mass scalars, endpoint indices)** and a **cold record** (`XA, XB`, stick anchors, sweep state) so **1.5M+ simultaneous contact rows** fit inside a single `128 MiB` binding.
3. **Local moving-origin `f32` pose accumulators**: Store GPU body positions as `home + delta` in `f32`, rebasing `home_i` per coordinate only when $|\delta_i|$ exceeds $2\times$ body half-extent. This preserves sub-micrometer `f32` precision even $20\text{ m}$ from the world origin (`06_all_terrain_car`, `14_gyroid_stack_100k`).
4. **Morton Z-order body layout & JIT WGSL shape specialization**: Compile the scene's distinct SDF DAGs into inlineable WGSL functions (`eval_shape_S`, `grad_shape_S` via forward-mode AD on the AST), and store grid-generated bodies in spatial Z-order for L1/L2 cache locality.

### 3.2 GPU Multi-Level Spatial Hash Broadphase
- Bound each body's deformed world AABB grown by its swept step motion ($\lVert\mathbf{v}\rVert h + \lVert\boldsymbol{\omega}\rVert r_{\max} h + \text{mode/param margin}$).
- Hash each body into the finest power-of-two grid level ($4\times$ cell width per level) whose cell exceeds the body's diameter, all sharing one open-addressed / atomic hash table. Each body probes its own level and occupied coarser levels so large static floors/walls (`14` ground, `06` 20 m track) never degenerate into $O(N)$ all-pairs checks.

### 3.3 Scalable GPU General SDF Narrowphase (Not a Workgroup per Pair Every Step!)
Launching a 64-thread octree B&B workgroup on every overlapping AABB pair every step costs $>70\text{ ms}$ at 100k bodies. Split GPU SDF narrowphase into three fast GPU passes:
1. **Pass 1 — Two-Probe Lipschitz Reject (1 thread per candidate pair)**:
   For any Lipschitz-bounded SDFs, if $\hat{f}_A(\mathbf{c}_B) > r_B + \delta_{\text{reach}}$ or $\hat{f}_B(\mathbf{c}_A) > r_A + \delta_{\text{reach}}$, no contact within $\delta_{\text{reach}}$ can exist. This drops ~50% of AABB overlaps in two field evaluations!
2. **Pass 2 — Carried Material-Witness Polish & Motion Gate (1 thread per carried witness)**:
   - Every active pair caches up to $K \le 8$ rest-space witness pairs $(\mathbf{X}_A, \mathbf{X}_B)$ plus the relative pose $\mathbf{T}_{AB}^{\text{last}}$ at its last full B&B search.
   - Polish carried witnesses at the new pose (1 thread per point; along flat/edge directions with low curvature, keep the witness anchored to its material point so edge contacts don't all slide to one end and tip!).
   - **Skip the full workgroup B&B search** if relative pose $(\Delta\mathbf{p}_{AB}, \Delta\theta_{AB} r_B, \Delta\mathbf{s})$ moved by $< 0.5\%$ of pair scale since $\mathbf{T}_{AB}^{\text{last}}$ (re-searching staggered 1 step in 16 so no slow drift ever goes unseen). In a 100k stack, 80–90% of pairs take only Pass 2!
3. **Pass 3 — Workgroup $2$-Lipschitz Branch-and-Bound + Mollified-Stencil Crease Polishing (1 workgroup per queued search pair)**:
   - Subdivide the AABB overlap ($4^3 \to 2^3 \to 2^3$) on $T(\mathbf{p}) = 2\max(\hat{f}_A(\mathbf{p}), \hat{f}_B(\mathbf{p}))$, pruning cells with $T(\mathbf{c}_{\text{cell}}) - 2\lVert\mathbf{h}\rVert_2 > \delta_{\text{reach}}$, expanding deepest cells first if a level approaches workgroup capacity, and selecting spatially spread basin seeds (deepest + farthest-point spread across the active contact band + NMS basins).
   - **Crease-safe mollified-stencil polishing + zero-stencil extrapolation**:
     Polishing directly on raw $C^0$ boolean creases (`intersect` lenses in `01`, V-thread crests in `04`, spur/escape teeth in `05`, slotted cards in `12`, Gyroid-carved bricks in `13`/`14`) causes finite-difference gradients and $2\times 2$ tangent Hessians to jump wildly across faces!
     - Evaluate a **4-point tetrahedral mollified field** $\bar{f}_i(\mathbf{p}; \epsilon_s) = \frac{1}{4}\sum_{a=1}^4 \tilde{d}_i(\mathbf{p} + \epsilon_s \mathbf{v}_a)$ and tetrahedral gradient ($\epsilon_s \approx 0.008\,s_{\text{pair}}$) during balance + tangential descent (keeping a step only when $\max(\bar{f}_A, \bar{f}_B)$ strictly decreases). Because $\bar{f}_i$ is $C^1$-smooth across sharp ridges and corners, $\nabla\bar{f}_A$ and $\nabla\bar{f}_B$ naturally oppose at edge-edge, corner-face, and rim-surface contacts without CPU GJK/Wolfe post-passes!
     - **Zero-stencil gap extrapolation**: Because averaging over $\epsilon_s$ rounds convex corners by $O(\epsilon_s)$, extrapolate the converged gap linearly to $\epsilon_s \to 0$ using one inner stencil sample at $\frac{3}{4}\epsilon_s$ ($V(0) \approx 4 V(\frac{3}{4}\epsilon_s) - 3 V(\epsilon_s)$ when gradient variance indicates a crease, and exact $f_i(\mathbf{p}^*)$ on smooth patches). This gives sharp sub-$0.1\text{ mm}$ crease resting depth AND chatter-free normals!
4. **Thin-Shell & Fast-Impact Swept Crossing Guard (`02`, `12_thin_plates_and_cards`)**:
   - In `12_thin_plates_and_cards`, spheres at $18\text{ m/s}$ travel $75\text{ mm}$ per $1/240\text{ s}$ step — **$25\times$ thicker** than the $3\text{ mm}$ `shell` shield! A speculative AABB margin alone fails completely because by step end the sphere has crossed the `shell` medial axis (`child.sdf = 0`) where the normal flips sign!
   - **Mandatory guard**: Whenever relative step displacement $\lVert\mathbf{v}_A - \mathbf{v}_B\rVert h$ exceeds $0.35\,\min(w_{\text{min},A}, w_{\text{min},B})$ on a candidate pair, evaluate $T_{AB}(\tau)$ along the swept trajectory chord $\tau \in [0, 1]$ (via Lipschitz sphere-tracing / bisection to first impact $\tau^* \in [0, 1]$, or local pair/island substeps) and anchor the contact witness and normal on the **entry side** of the thin wall!

### 3.4 GPU Primal AVBD Solver + Hybrid Articulated Chain Projection

Augmented Vertex Block Descent (Giles et al., SIGGRAPH 2024) solves the coupled nonlinear variational step in **primal body space** with augmented-Lagrangian dual memory:

$$\min_{\mathbf{q}} \sum_b \left[\frac{1}{2 h^2}(\mathbf{q}_b - \tilde{\mathbf{q}}_b)^T \mathbf{M}_b (\mathbf{q}_b - \tilde{\mathbf{q}}_b) + V_{\text{el},b}(\mathbf{q}_b)\right] + \sum_r \Phi_{D_r}\big(C_r(\mathbf{q});\, \lambda_r, k_r\big).$$

Implement each step as follows:
1. **Symplectic / Vilmart Inertial Predictor $\tilde{\mathbf{q}}_b$ (No BDF1 Free-Flight Damping!)**:
   - Advance linear velocity by gravity & external forces, and advance rigid attitude via **Vilmart's exact-momentum symmetric free-top splitting** ($a/2 \circ c/2 \circ \mathbf{L} \circ c/2 \circ a/2$ around principal body axes and spatial angular momentum $\mathbf{L}$) to form the unconstrained target pose $\tilde{\mathbf{q}}_b = (\tilde{\mathbf{c}}_b, \tilde{q}_b, \tilde{\mathbf{s}}_b)$.
   - For deformable bodies with nonzero $\mathbf{H}_s(\mathbf{s})$ (`swirl_ball` in `09`) or elastic bounce (`10`), compute $\tilde{\mathbf{q}}_b$ via a momentum-preserving midpoint / Störmer-Verlet predictor using the exact 6-sigma-point affine cubature (or pre-binned reference quadrature for `bump`/`trig` modes) so free-flight energy and momentum are conserved to $\le 10^{-5}$ in `f32`!
2. **Adaptive Multiplier & Stiffness Warm-Starting**:
   - Matched persistent contacts and joints inherit decayed multipliers $\lambda_r \leftarrow \alpha\gamma\,\lambda_r^-$ and warm penalties $k_r \leftarrow \max(k_{\min}, \gamma\,k_r^-)$ ($\alpha \approx 0.95, \gamma \approx 0.99$), advancing $\mathbf{q}_b$ from $\tilde{\mathbf{q}}_b$ using the warm forces before the first sweep.
   - Sticking friction contacts preserve their rest-space anchor pair $(\mathbf{X}_A^{\text{stick}}, \mathbf{X}_B^{\text{stick}})$ so tangential displacement $\mathbf{t}_{1,2}\cdot(\mathbf{x}_A(\mathbf{X}_A^{\text{stick}}) - \mathbf{x}_B(\mathbf{X}_B^{\text{stick}}))$ acts as a true static-friction spring within the Coulomb cone $\lVert\boldsymbol{\lambda}_t\rVert_2 \le \mu |\lambda_n|$ (`01`, `04`, `06`).
3. **Persistent Graph Coloring**:
   - Color the body adjacency graph on the GPU using persistent Jones-Plassmann / 32-bit neighbor-mask rounds (carrying colors from the previous step and recoloring only newly conflicting bodies in 2–4 rounds; small isolated islands of $\le 32$ bodies can run all sweeps inside a single workgroup `SOLVE_SMALL` without global kernel launch overhead!).
4. **Colored Primal Body Pass (Register Block-Cholesky)**:
   - For each color $c$, every body $b$ of color $c$ runs in parallel (for small colors, split high-degree bodies' contact loops across 2–8 warp lanes and reduce in shared memory).
   - Assemble the $(6+m)\times(6+m)$ SPD primal system **in registers** (three $3\times 3$ blocks for $m=0$ rigid bodies so Metal/Vulkan never spills `array<f32, 36>` to device memory!):
     $$\mathbf{H}_b = \frac{1}{h^2}\mathbf{M}_b + \mathbf{K}_{\text{el},b} + \sum_{r \ni b} k_r\,\mathbf{J}_{r,b}^T \mathbf{J}_{r,b}, \qquad \mathbf{g}_b = \frac{1}{h^2}\mathbf{M}_b(\mathbf{q}_b - \tilde{\mathbf{q}}_b) + \mathbf{f}_{\text{el},b}(\mathbf{q}_b) + \sum_{r \ni b} \mathbf{J}_{r,b}^T \Pi_{D_r}\big(\lambda_r + k_r C_r(\mathbf{q})\big),$$
     solve $\mathbf{H}_b \Delta\mathbf{q}_b = -\mathbf{g}_b$ by register block-Cholesky, and update $\mathbf{q}_b \leftarrow \mathbf{q}_b \oplus \Delta\mathbf{q}_b$.
   - **Curved SDF row refresh**: On smooth curved contacts (V-threads `04`, cylinder escapement `05`, mogul tires `06`, wave surfer `08`), refresh $C_n(\mathbf{q})$ and $\mathbf{n}$ from the live SDF during sweeps so sliding bodies track curved surfaces directly without flat-plane digging!
   - **Single shared world witness $\mathbf{p}^*$**: Evaluate moment arms of both endpoints at the single shared world witness $\mathbf{p}^*$ so friction and overlap impulses never inject spurious torque $(\mathbf{p}_B - \mathbf{p}_A)\times\boldsymbol{\lambda}_t$ (`09`).
5. **Parallel Dual Update & Coupled Friction Cone**:
   - Update normal multiplier $\lambda_n \leftarrow \Pi_{\mathbb{R}_-}(\lambda_n + k_n C_n(\mathbf{q}))$, project tangential pair $\boldsymbol{\lambda}_t$ onto the isotropic disk $\lVert\boldsymbol{\lambda}_t\rVert_2 \le \mu |\lambda_n|$ (using the $2\times 2$ principal tangent metric so anisotropic bodies slide strictly opposite slip!), clamp bounded motor efforts to $[-F_{\max}, +F_{\max}]$, and ramp $k_r \leftarrow \min(\beta k_r, k_{\max})$ ($\beta \approx 2\text{--}4$).
6. **Hybrid GPU Bilateral Chain/Tree Condensation + Post-Stabilization**:
   - Pure local 2-color sweeps require $>1{,}000$ iterations on $32$-link $1000:1$ heavy-tip chains (`10_chains_squash_and_scale`). Pair the AVBD sweeps with an **exact $O(N)$ tree / block-tridiagonal bilateral joint projection** (executed in a single GPU workgroup per articulated tree/chain, with inverse-mass-orthogonalized 5-DOF/6-DOF joint rows!), followed by:
   - Velocity recovery $\mathbf{v}_q^+ = (\mathbf{q}^+ \ominus \mathbf{q}^-) / h$ (preserving momentum invariants on free islands), and **one velocity-free post-stabilization sweep** that removes any residual overlap or bilateral anchor drift without injecting velocity or rocking energy!

---

## 4. Scenario & Trajectory File Formats

### 4.1 Top-Level `sdp-scenario-2` Object

```json
{
  "format": "sdp-scenario-2",
  "id": "scenario_id",
  "title": "Human-readable description",
  "dt": 0.004166666666666667,
  "duration": 3.0,
  "output_hz": 60,
  "gravity": [0.0, 0.0, -9.81],
  "shapes": { "reusable_name": { ... } },
  "bodies": [ ... ],
  "joints": [ ... ],
  "forces": [ ... ],
  "no_collide": [ ["body_a", "body_b"] ],
  "checks": [ ... ]
}
```
All units are SI (`m`, `kg`, `s`, `rad`, `N`, `Pa`). Quaternions are scalar-first **`[w, x, y, z]`** (identity `[1, 0, 0, 0]`). `1 / (dt * output_hz)` is always a positive integer.

### 4.2 Shape Algebra (`shapes` and `body.shape`)

Any shape slot accepts either a library name `shapes[key]` or an inline shape object:
1. **`sphere`**: `{"type": "sphere", "r": r}` — $f(\mathbf{X}) = \lVert\mathbf{X}\rVert_2 - r$.
2. **`box`**: `{"type": "box", "half": [hx, hy, hz], "round": rr}` (`rr` default `0.0`) — outer half-extents $\mathbf{h}$, core $\mathbf{h} - rr$:
   $$\mathbf{q} = |\mathbf{X}| - (\mathbf{h} - rr), \qquad f(\mathbf{X}) = \lVert\max(\mathbf{q}, \mathbf{0})\rVert_2 + \min(\max(q_x, q_y, q_z), 0) - rr.$$
3. **`capsule`**: `{"type": "capsule", "r": r, "half_length": a}` — segment $[-a, +a]$ along local **$z$-axis**.
4. **`torus`**: `{"type": "torus", "R": R, "r": r}` — major ring of radius $R$ in local **$xy$-plane**, tube radius $r$.
5. **`transform`**: `{"type": "transform", "offset": [ox, oy, oz], "quat": [w, x, y, z], "scale": sc, "coord_offset": [[k, dx, dy, dz], ...], "child": S}`:
   $$\mathbf{o}(\mathbf{s}) = \text{offset} + \sum_{(k, \mathbf{d})} s_k \mathbf{d}, \qquad f(\mathbf{X}, \mathbf{s}, t) = sc \cdot f_{\text{child}}\!\left(\frac{\mathbf{R}(q)^T(\mathbf{X} - \mathbf{o}(\mathbf{s}))}{sc},\ \mathbf{s},\ t\right).$$
6. **`union`**: `{"type": "union", "round": rr, "children": [...]}` — $\min_i f_i(\mathbf{X}) - rr$. Each child may be a shape node or shorthand `{"shape": S, "offset": [...], "quat": [...], "scale": ..., "coord_offset": [...]}`.
7. **`smooth_union`**: `{"type": "smooth_union", "k": k, "round": rr, "children": [...]}` — folds left-to-right with $\operatorname{smin}(a, b, k) = \min(a, b) - \frac{\max(k - |a - b|, 0)^2}{4k}$, then subtracts $rr$.
8. **`intersect`**: `{"type": "intersect", "round": rr, "children": [...]}` — $\max_i f_i(\mathbf{X}) - rr$.
9. **`difference`**: `{"type": "difference", "round": rr, "base": A, "subtract": B}` (or `"children": [A, B]`) — $\max(f_A(\mathbf{X}), -f_B(\mathbf{X})) - rr$.
10. **`shell`**: `{"type": "shell", "thickness": w, "round": rr, "child": S}` — $|f_{\text{child}}(\mathbf{X})| - w - rr$ (total wall thickness $2(w + rr)$).
11. **`extrude`**: `{"type": "extrude", "half_height": h, "round": rr, "child": S}` — exact extrusion of $d_2 = f_{\text{child}}(X_x, X_y, 0)$ over $X_z \in [-h, +h]$:
    $$d_z = |X_z| - h, \qquad f(\mathbf{X}) = \operatorname{hypot}\big(\max(d_2, 0), \max(d_z, 0)\big) + \min\big(\max(d_2, d_z), 0\big) - rr.$$
12. **`revolve`**: `{"type": "revolve", "R": R, "round": rr, "child": S}` — $f_{\text{child}}(\operatorname{hypot}(X_x, X_y) - R, X_z, 0) - rr$.
13. **`polar_repeat`**: `{"type": "polar_repeat", "count": N, "child": S}` — $\Delta\theta = 2\pi / N$, $\theta_s = \operatorname{round}(\operatorname{atan2}(X_y, X_x)/\Delta\theta)\Delta\theta$, evaluating $f_{\text{child}}(X_x\cos\theta_s + X_y\sin\theta_s, -X_x\sin\theta_s + X_y\cos\theta_s, X_z)$.
14. **`expr`**: `{"type": "expr", "bounds": [bx, by, bz], "lipschitz": L, "vars": {"name": val, ...}, "expr": "let a = ...; return ..."}`:
    - Bounding box is $[-\mathbf{b}, +\mathbf{b}]$ (used for quadrature, surface sampling, and broadphase AABB; not an automatic CSG clip).
    - Inputs: `x, y, z`, `t`, `s0, s1, s2, s3` (`0.0` when absent), `pi`, `tau`, and `vars`.
    - Semicolon-separated `let IDENT = EXPR;` bindings followed by `return EXPR` using `+ - * /` and `sin, cos, tan, atan2, sqrt, abs, min, max, clamp(v, lo, hi), hypot(a, b), sign, round, floor, sq(v), smin(a, b, k)`. Only AST free variable references to `s0..s3` or `t` mark an `expr` as `parametric`.

### 4.3 Bodies, `grid_3d` Instancing Generators, Modes, and Programs (`bodies`)

Each element of `"bodies"` is either a single body object or a deterministic **`"generator": "grid_3d"`** block:

```json
{
  "generator": "grid_3d",
  "name_prefix": "gbrick_",
  "motion": "dynamic",
  "shape": "gyroid_brick",
  "count": [64, 80, 20],
  "origin": [1.20, -3.95, 0.0403],
  "spacing": [0.094, 0.100, 0.0804],
  "stagger": [0.0, 0.020],
  "quat": [1.0, 0.0, 0.0, 0.0],
  "yaw_step_per_z": 0.0,
  "mass": 0.18,
  "mu": 0.52
}
```
Expansion order (exact match with `verify.py` `expand_body_specs`): for `ix` in `0..nx-1`, for `iy` in `0..ny-1`, for `iz` in `0..nz-1` (`idx = (ix * ny + iy) * nz + iz`), creates body `f"{name_prefix}{idx:06d}"` at `pos = [ox + ix*dx + (iz%2)*stx, oy + iy*dy + (iz%2)*sty, oz + iz*dz]` with `quat = quat_mul(axis_angle_quat([0,0,1], iz * yaw_step_per_z), base_quat)`. Note that all instances sharing a shape share one reference quadrature and one WGSL shape function!

#### Single Body Fields & Prescribed Programs
- `motion`: `"dynamic"` (default), `"static"`, or `"kinematic"`.
- `density` ($\text{kg}/\text{m}^3$, default `1000.0`) or `mass` ($\text{kg}$); `mu` (default `0.5`); `material: {"E": Pa, "nu": 0.3}`.
- **`modes`**:
  1. `{"type": "exp_diag", "g": [gx, gy, gz]}`
  2. `{"type": "linear", "terms": [...]}` with polynomial/bump terms `{"c": [cx, cy, cz], "pow": [px, py, pz], "bump": [bx, by, bz], "radius": rho}` ($w(\mathbf{X}) = (1 - \lVert\mathbf{X}-\mathbf{b}\rVert^2/\rho^2)_+^3$) or wave terms `{"c": [cx, cy, cz], "trig": "sin"|"cos", "k": [kx, ky, kz], "phase": phi}`.
- **Driven coordinate & kinematic body programs** (unified zero-initial-jump formula matching `verify.py` `eval_program`!):
  Given `base` (`program.s0` if present, else `coord.s0` or `body.pos`) and `program: {"v": v, "amp": A, "omega": w, "phase": phi}`:
  $$\text{val}(t) = \text{base} + v\,t + A\big(\sin(w\,t + \varphi) - \sin\varphi\big), \qquad \text{rate}(t) = v + A\,w\cos(w\,t + \varphi), \qquad \text{acc}(t) = -A\,w^2\sin(w\,t + \varphi).$$
  Kinematic bodies accept either `program` (with optional `spin_axis`, `spin_rate`) or `kinematic: {"vel", "omega", "osc_pos": {"axis", "amp", "omega", "phase"}}` (likewise using $\sin(\omega t + \varphi) - \sin\varphi$).

### 4.4 Joints & Constraints (`joints`)

Endpoints `a`, `b` name bodies or `null` (static world frame). Anchors `pa`, `pb` and axes `axis_a`, `axis_b` are body-local rest coordinates. Joint-connected body pairs (`ball`, `hinge`, `slider`, `weld`, `distance`, `cable`) do not collide unless `"collide": true`.
1. **`ball`** (3 bilateral rows): $\mathbf{x}_a(\mathbf{p}_a) = \mathbf{x}_b(\mathbf{p}_b)$.
2. **`weld`** (6 bilateral rows): $\mathbf{x}_a(\mathbf{p}_a) = \mathbf{x}_b(\mathbf{p}_b)$ and $\mathbf{R}_a^T\mathbf{R}_b = \mathbf{R}_a(0)^T\mathbf{R}_b(0)$.
3. **`hinge`** (5 bilateral rows + optional `spring: {stiffness, damping, rest, ref_a, ref_b}`, `motor: {target_rate, max_effort}`, `limits: [lo, hi]`).
4. **`slider`** (5 bilateral rows locking relative rotation and transverse offset along $\mathbf{u}_a = \mathbf{R}_a\hat{\mathbf{a}}_a$ + optional `spring`, `motor`, `limits`).
5. **`distance`** (1 bilateral row $d = L_0$ if no `spring`, or compliant spring-damper if `spring` is present; `length` defaults to initial $t=0$ distance).
6. **`cable`** (1 unilateral row): $d \le \text{max\_length}$ (also accepts `"length"`).
7. **`coord_coupling`**: `{"type": "coord_coupling", "terms": [{"body": B, "coord": k, "weight": w}, ...], "bias": b, "unilateral": bool}` enforcing $g(\mathbf{s}) = b + \sum w_i s_{B_i, k_i} = 0$ (or $\ge 0$ when `"unilateral": true`).

### 4.5 Reference Quadrature
`verify.py` integrates mass properties and continuum energies on the reference domain $\Omega_0|_{t=0,\mathbf{s}=\mathbf{0}}$ by subdividing the shape's `bbox` into $n^3$ cells ($n = 28$ when $m > 0$, $n = 24$ when $m = 0$, doubling once if empty on ultra-thin shells), placing $2\times 2\times 2$ Gauss-Legendre points on interior cells ($f_0(\mathbf{c}) \le -\frac{1}{2}L\lVert\mathbf{h}\rVert_2$) and $4\times 4\times 4$ midpoint subcells kept where $f_0 < 0$ on boundary cells ($|f_0(\mathbf{c})| < \frac{1}{2}L\lVert\mathbf{h}\rVert_2$). Matching this reference quadrature at scene load ensures conserved quantities match `verify.py` to machine precision.

### 4.6 Trajectory Output Formats (`OUTPUT_STEM.json` [+ `OUTPUT_STEM.bin`])

#### Option A: Streaming Binary Format (`sdp-trajectory-bin-1`) — Recommended for All Scenes, Required for $N \ge 1{,}000$
Write metadata to `OUTPUT_STEM.json` and raw packed little-endian frames to `OUTPUT_STEM.bin`:

```json
{
  "format": "sdp-trajectory-bin-1",
  "scenario_id": "14_gyroid_stack_100k",
  "dtype": "float32",
  "binary_file": "14_gyroid_stack_100k.bin",
  "bodies": "@scenario_dynamic",
  "coord_counts": null,
  "times": [0.0, 0.1, 0.2, "..."],
  "stats": {
    "gpu_device": "Apple M-series",
    "step_ms_p50": 22.4,
    "step_ms_p95": 29.8,
    "step_ms_nosleep_p50": 22.4
  }
}
```
- `"bodies": "@scenario_dynamic"` indicates the exact order of dynamic bodies in `INPUT.json` (after `grid_3d` expansion), avoiding serializing 102,401 name strings!
- In `OUTPUT_STEM.bin`, for each frame $k = 0 \dots N_{\text{frames}}-1$ and each dynamic body $j = 0 \dots N_{\text{dyn}}-1$, write `13 + 2 * m_j` contiguous little-endian `float32` (or `float64` when `"dtype": "float64"`) scalars:
  `[cx, cy, cz, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz, s_0..s_{m_j-1}, sdot_0..sdot_{m_j-1}]`.

#### Option B: Inline JSON Format (`sdp-trajectory-1`) — Suitable for Small Scenes
```json
{
  "format": "sdp-trajectory-1",
  "scenario_id": "05_mechanical_clock",
  "bodies": ["barrel", "escape", "balance"],
  "times": [0.0, 0.008333333333333333, "..."],
  "frames": [
    { "c": [[...]], "q": [[...]], "v": [[...]], "w": [[...]], "s": [[]], "sdot": [[]] }
  ],
  "stats": {
    "gpu_device": "Apple M-series",
    "step_ms_p50": 0.45,
    "step_ms_p95": 0.82,
    "step_ms_nosleep_p50": 0.45
  }
}
```

---

## 5. Official Benchmark Suite (`scenarios/01..14.json`)

Every scenario in `scenarios/` is SHA-256 locked in `verify.py` and includes an active-phase GPU step-time gate (`step_ms_nosleep_p50`, measured with sleeping **off**):

| ID | Bodies (Dyn) | Scenario & Adversarial Focus | `nosleep` Gate |
|---|---:|---|---:|
| `01_crossed_lenses` | 5 (2) | Sharp biconvex `intersect` lenses in a wide 4-point crossed crease saddle under reversing shear | $\le 1.5\text{ ms}$ |
| `02_bowl_and_jacks` | 13 (11) | $5\text{ mm}$ `shell` hemispherical bowl catching a $6\text{ m/s}$ ball and 10 non-convex 6-arm jacks | $\le 2.0\text{ ms}$ |
| `03_gyroid_sorter` | 9 (3) | Twisted triply-periodic Gyroid `expr` labyrinth ($\lVert\nabla f\rVert \ne 1$) sorting $7\text{ mm}$ beads from a $23\text{ mm}$ sphere | $\le 1.5\text{ ms}$ |
| `04_vthread_nut_and_bolt` | 2 (1) | Free 6-DOF hex nut (`3.5` engaged turns) spinning `7.6` revolutions down a tightly wound $16\text{ mm}$-pitch sharp $45^\circ$ V-thread `expr` bolt and stopping dead on the hex head seat | $\le 1.5\text{ ms}$ |
| `05_mechanical_clock` | 3 (3) | Full 3D watch: 24:12 extruded SDF spur-gear train driving a 15-tooth Graham cylinder escapement & $2.5\text{ Hz}$ hairspring balance | $\le 2.0\text{ ms}$ |
| `06_all_terrain_car` | 10 (9) | Sprung 4-wheel car (`slider` + `hinge` + `spring` + `motor`) with treaded toroidal SDF tires traversing a $20\text{ m}$ `expr` mogul & ramp course | $\le 2.0\text{ ms}$ |
| `07_squishy_toy_stack` | 10 (6) | Stack of 3 Neo-Hookean squishy creatures whose `bump` eyes bulge via unilateral `coord_coupling` to strike a hinged paddle and settle, plus a hanging tension control creature | $\le 2.5\text{ ms}$ |
| `08_portable_hole_and_wave` | 10 (3) | Sliding CSG `difference` portable hole (`coord_offset`) dropping a sphere into a walled catch tray while a wide tripod straddles it, beside a `trig` wave-surfing floor | $\le 1.5\text{ ms}$ |
| `09_conservation_oracles` | 4 (4) | Zero-g invariants (`f32`-calibrated): nonlinear zero-momentum swirl (`swirl_ball`), Dzhanibekov flip (`triaxial_box`), and momentum-neutral overlap separation | $\le 1.0\text{ ms}$ |
| `10_chains_squash_and_scale` | 40 (37) | 32-link $1000:1$ heavy-tip chain, strict low-damping Neo-Hookean squash rebound ($\ge 82\text{ mm}$ apex), and $1\text{ mm}$ micro-stack ($\le 2\,\mu\text{m}$ overlap) | $\le 2.5\text{ ms}$ |
| `11_deformable_zoo_pile` | 69 (64) | 64 deformable non-convex cogged rings & 6-arm jacks settling quietly into a scalloped CSG bin | $\le 3.5\text{ ms}$ |
| `12_thin_plates_and_cards` | 22 (16) | Six $18\text{ m/s}$ steel pellets ($75\text{ mm}$/step = $25\times$ wall!) striking a $3\text{ mm}$ `shell` shield + 10 slotted $2.4\text{ mm}$ SDF cards stacking cleanly | $\le 2.5\text{ ms}$ |
| `13_gyroid_blocks_16k` | 16,389 (16,384) | **16,384** non-convex Gyroid-carved `expr` blocks settling in a walled bin | $\le 18.0\text{ ms}$ |
| `14_gyroid_stack_100k` | 102,402 (102,401) | **102,400** non-convex Gyroid-carved `expr` bricks in a 20-course masonry array struck at $14\text{ m/s}$ by a $220\text{ kg}$ spiked SDF wrecker | $\le 45.0\text{ ms}$ |

Run verification at any time with:

```sh
uv run --with numpy python3 verify.py selftest
uv run --with numpy python3 verify.py validate scenarios/*.json
./run.sh ./sdf-sim ./results
uv run --with numpy python3 verify.py suite scenarios ./results
```
