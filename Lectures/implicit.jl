### A Pluto.jl notebook ###
# v1.1.0

using Markdown
using InteractiveUtils

# ╔═╡ f1ba3d3c-d0a5-4290-ab73-9ce34bd5e5f6
using PlutoUI, PlutoUI.ExperimentalLayout, HypertextLiteral, PlutoTeachingTools

# ╔═╡ 64250438-9ba6-44f7-b4a0-fcd5d72f05e5
using LinearAlgebra, RowEchelon

# ╔═╡ 40baa108-eb68-433f-9917-ac334334f198
@htl("""
<p align=center style=\"font-size: 40px;\">Implicit Differentiation</p><p align=right><i>Benoît Legat</i></p>
$(PlutoTeachingTools.ChooseDisplayMode())
$(PlutoUI.TableOfContents(depth=1))
""")

# ╔═╡ d6797e7b-fa78-4366-b88f-9925f72a5d0f
md"""
# Differentiating numerical procedures

Consider a program that numerically converge to solutions:
```julia
function f(x)
	while abs(error) > tol
    	y += # Make some step in the right direction
    	error = # update error
	end
	return y
end
```
"""

# ╔═╡ d907c5d7-f517-467a-a840-f94868ad7680
md"""
## Square root example

To illustrate consider [this Jax example](https://docs.jax.dev/en/latest/advanced-autodiff.html#example-implicit-function-differentiation-of-iterative-implementations) rewriting ``x^2 = a`` into ``2x^2 = x^2 + a`` or ``x = (x + a/x)/2``
"""

# ╔═╡ 5c39f536-346c-48bd-a3c7-acaefb849b9f
function fixed_point(f, x)
    fx = f(x)
	while abs(x - fx) > 1e-6
		x = fx
		fx = f(x)
	end
	return x
end

# ╔═╡ a73e6557-9fed-4a1e-9e8e-c67e500eba5b
my_sqrt(a) = fixed_point(x -> (x + a / x) / 2, a)

# ╔═╡ abee47e4-1b75-4466-908a-e14113b181ab
my_sqrt(2)

# ╔═╡ 23049939-1b3a-4328-b159-99c3f1470e39
md"## AD through fixed point"

# ╔═╡ c9603b16-113b-4e05-8517-d814b0879ab8
md"""
# Implicit function theorem

> *In a sense, the implicit function theorem can be thought as the mother theorem, as it can be used to prove envelope theorems, the adjoint state method and the inverse function theorem.* Section 11.6 of [The Elements of Differentiable Programming book](https://diffprog.github.io/)
"""

# ╔═╡ b23a4c1d-cf35-42e6-b286-7fbcdddfd424
md"""
## Inverse function theorem

We write ``D f`` for the Jacobian and ``D_i F`` for the Jacobian with respect to the ``i``-th argument.

Assume
* ``f : \mathcal{W} \to \mathcal{W}`` is ``C^2``
* ``D f(w_0)`` is **invertible**

Then
* ``f`` is bijective from a neighborhood of ``w_0`` to a neighborhood of ``f(w_0)``
* For ``\omega`` in a neighborhood of ``f(w_0)``, ``f^{-1}`` is ``C^2`` and ``D f^{-1}(\omega) = (D f(f^{-1}(\omega)))^{-1}``
"""

# ╔═╡ 0b091706-da13-41f8-9852-4fa685a0fa95
md"""## Example"""

# ╔═╡ 114b2603-81da-4a5c-baa1-4d95f456aeb3
function ift(case, F_def, ift_inv, ift_eq)
	return md"""
## Implicit function theorem ($case case)

Assume
* $F_def
* ``(w_0, \lambda_0)`` such that ``F(w_0, \lambda_0) = 0`` and $(ift_inv.content[].content)
* ``F(w, \lambda)`` is ``C^2`` in a neighborhood ``\mathcal{U}`` of ``(w_0, \lambda_0)``

Then there exists a neighborhood ``\mathcal{V} \subseteq \mathcal{U}`` where exists ``w^\star(\lambda)`` such that
$ift_eq
"""
end;

# ╔═╡ 2b30ae9e-e537-4ad1-a25e-570709c7d517
ift(
	"univariate",
	md"``F: \mathbb{R} \times \mathbb{R} \to \mathbb{R}``",
	md"``D_1 F(w_0, \lambda_0) \neq 0``",
	md"""
```math
\begin{align}
w^\star(\lambda_0) & = w_0\\
F(w^\star(\lambda), \lambda) & = 0,
\qquad\qquad\qquad \forall(w^\star(\lambda),\lambda)\in \mathcal{V}\\
D w^\star(\lambda) & = -\frac{D_2 F(w^\star(\lambda), \lambda)}{D_1 F(w^\star(\lambda), \lambda)}
\end{align}
```
""",
)

# ╔═╡ c1efb93f-efd8-487a-94d2-aa7ecedb61b8
ift(
	"multivariate",
	md"``F: \mathcal{W} \times \Lambda \to \mathcal{W}``",
	md"``D_1 F(w_0, \lambda_0)`` is invertible",
	md"""
```math
\begin{align}
w^\star(\lambda_0) & = w_0\\
F(w^\star(\lambda), \lambda) & = 0,
\qquad\qquad\qquad \forall(w^\star(\lambda),\lambda)\in \mathcal{V}\\
D w^\star(\lambda) & = -D_1 F(w^\star(\lambda), \lambda)^{-1}D_2 F(w^\star(\lambda), \lambda)
\end{align}
```
""",
)

# ╔═╡ bb4e1c20-1d24-494a-82ae-433e8ba56110
md"""
# Implicit VJP and JVP

How can we integrate implicit function in a chain of functions ? Say, ``s_{k-1} = \lambda`` and ``f_k(\lambda) = w^\star(\lambda)`` such that ``F(w^\star(\lambda), \lambda) = 0``.
"""

# ╔═╡ 0fc437e3-37cc-4905-8bf9-3e8b9155d6e8
md"""
## Pushforward operator (JVP)

Let ``A = -D_1 F(w^\star(\lambda), \lambda)`` and ``B = D_2 F(w^\star(\lambda), \lambda)``.
Assuming the condition of the IFT holds, we have
```math
A \partial w^\star(\lambda)/\partial s_0 =
B \partial \lambda/\partial s_0
```
Given a forward tangent ``t_{k-1} = \partial \lambda / \partial s_0``,
the forward tangent ``t_{k} = \partial w^\star(\lambda) / \partial s_0`` can be obtained
by solving the linear system:
```math
\begin{align}
A t_k & =
B t_{k-1}\\
t_k & =
A^{-1} B t_{k-1}
\end{align}
```
"""

# ╔═╡ e9fd46e4-78ce-4cba-b20f-1c997c80e842
md"""
## Interlude: Repeated linear system solve

We need to solve the system ``At_k = Bt_{k-1}`` once by forward tangent, so once by entry of ``s_0`` in case of forward-mode AD.
We may also pre-compute ``A^{-1}B`` by solving one linear system by column of ``B``.
In both case, we need to solve several linear system with the **same** ``A`` matrix.
"""

# ╔═╡ fa019742-c473-4f1d-86ce-a795edbd1f92
A = [1 2; 3 4]

# ╔═╡ d0c4b33b-63e2-49dd-aff2-d9bd1bbb4661
b = [5, 6]

# ╔═╡ 1de5d608-dc91-4f4a-995b-3dcfad38b81c
md"Classical Gaussian elimination finds the solution for one vector only, even though the same row operations would be applied for different vectors."

# ╔═╡ c3b59d62-144e-4541-9007-19187f2fea1c
rref([A b])

# ╔═╡ 64c4e42c-e444-44f1-8318-befed7d11bb5
md"""
## Solution: precompute the LU decomposition

LU decomposition remember the row operations to make ``U`` triangular in the ``L`` matrix.
"""

# ╔═╡ 17f3594f-b568-416f-9a19-38bfd4d99dd0
F = lu(A)

# ╔═╡ 6f8714a1-1372-42f4-9b51-da93ef2ed4c9
md"""As ``L`` and ``U`` are triangular, solving the linear systems ``LUx = b`` can now be done by solving two simple linear systems (and permutation in case of pivoting)
1. ``Lc = b``
2. ``Ux = c``
"""

# ╔═╡ a04eac07-1aea-435a-b414-0bc42c5dfeb4
md"""
## Second-order AD for matrix-free Newton steps

A **Hessian–vector product** ``Hv=\nabla^2 f(x)v`` is the JVP of ``\nabla f``.
With AD it often costs about as much as a gradient evaluation. An iterative
solver can therefore work on ``Hp=-g``, where ``g=\nabla f(x)``, without forming
``H``. [Pearlmutter](https://mural.maynoothuniversity.ie/id/eprint/5501/1/BP_fast%20exact.pdf)

* **How many iterations?** A few Krylov iterations can give an inexact Newton
  step. Near a nondegenerate minimizer, inexact Newton can converge rapidly
  when the Newton residual is sufficiently small.
  [Inexact Newton methods](https://doi.org/10.1137/0719025)
* **When to switch?** Try a gradient or L-BFGS warm start, then test whether
  spending a few HVPs per step improves time to the target accuracy.
* **L-BFGS** uses recent steps ``s`` and gradient differences ``y`` to approximate
  the inverse Hessian. Starting with a positive-definite estimate, each update
  with ``s^\top y>0`` preserves positive definiteness and gives a descent
  direction for ``g\ne 0``. A Wolfe line search along a descent direction
  guarantees ``s^\top y>0``.
  [Liu and Nocedal](https://users.iems.northwestern.edu/~nocedal/PDFfiles/limited-memory.pdf) (see [`JSOSolvers.lbfgs`](https://jso.dev/JSOSolvers.jl/stable/solvers/#JSOSolvers.lbfgs))
* **MINRES** minimizes ``\|Hp+g\|_2`` over a Krylov subspace when started at zero.
  For indefinite ``H``, even an exact Newton step can point uphill.
  [Saad and Schultz](https://doi.org/10.1137/0907058) (see [`Krylov.minres`](https://jso.dev/Krylov.jl/stable/solvers/sid/))
* **Trust-region Newton** minimizes ``g^\top p+\tfrac12 p^\top Hp`` subject to
  ``\|p\|_2\le\Delta``. Along a negative-curvature direction, the unconstrained
  quadratic tends to ``-\infty``. Two matrix-free solvers use HVPs.

  * **Steihaug–Toint truncated CG** takes a step to the boundary and stops
    when it detects nonpositive curvature or the next CG step would leave
    the ball. [Steihaug (1983)](https://doi.org/10.1137/0720042) (see `radius` and `linesearch` arguments of [`Krylov.cg`](https://jso.dev/Krylov.jl/stable/solvers/spd/#Krylov.cg))
  * **GLTR** uses Lanczos to minimize the model within the trust-region ball
    in a growing Krylov subspace. It can keep improving the step after
    reaching the boundary. [Gould et al. (1999)](https://doi.org/10.1137/S1052623497322735) (available in [`GALAHAD.jl`](https://github.com/ralna/GALAHAD))
"""

# ╔═╡ 52d90a6c-9a9e-4aeb-8305-e843330f2a74
md"""
## One HVP to choose a gradient step size

Keep the direction ``-g`` and write ``\phi(\alpha)=f(x-\alpha g)`` for ``g\ne 0``.
The slope at zero is ``\phi'(0)=-\|g\|^2`` and one HVP gives the curvature
``\phi''(0)=g^\top(Hg)``. The local quadratic model gives
```math
\phi(\alpha)\approx f(x)-\alpha\|g\|^2+\tfrac12\alpha^2 g^\top Hg,
\qquad
\alpha_\star=\frac{\|g\|^2}{g^\top Hg}\quad\text{if }g^\top Hg>0.
```

With trust-region radius ``\Delta``, cap ``\alpha_\star`` at ``\Delta/\|g\|``.
When ``g^\top Hg\le 0``, take the boundary step ``\alpha=\Delta/\|g\|``.
This is the **Cauchy step**, the first step of Steihaug–Toint truncated CG.
[Boumal, Absil and Cartis, Section 3 on the Cauchy step](https://arxiv.org/pdf/1605.08101#page=13)
"""

# ╔═╡ b19451b4-2a9e-4c25-888e-d72a13eb7589
md"## Interlude: Adjoint of inverse"

# ╔═╡ f369cf71-6eea-4aaa-b75d-79c2629ce88e
md"""
Consider a linear map ``A : \mathcal{X} \to \mathcal{Y}`` between linear spaces of the same dimension.
Assume ``A`` is invertible, what is the adjoint of ``A^{-1}`` ?
"""

# ╔═╡ ea41e038-21d8-4321-bc17-25eab0a8cbb2
md"""
## Pullback operator (VJP)

The pullback operation is the adjoint of the pushforward operator:
```math
\langle r, A^{-1} B t\rangle
=
\langle (A^{-1})^* r, B t\rangle
=
\langle (A^*)^{-1} r, B t\rangle
=
\langle B^*(A^*)^{-1} r ,  t\rangle
```
So the pullback operator maps ``r`` to ``B^*(A^*)^{-1} r``.

This means that it first solves the linear system ``A^*v = r`` (possibly in a matrix-free way) and then returns ``B^*v``.
"""

# ╔═╡ 10ca4307-929a-4e5f-942b-5d6c0e28e2be
md"""
# Sensitivity of a linear program

Consider the primal-dual pair of programs
```math
\begin{align}
\min & \,\, c^\top x & \max & \,\, b^\top y\\
Ax & = b & A^\top y & \le c\\
x & \ge 0
\end{align}
```

The Lagrangian function is
```math
\mathcal{L}(x, y) = c^\top x - y^\top (Ax - b) = y^\top b - (A^\top y - c)^\top x
```

The KKT equalities are
```math
\begin{align}
\frac{\partial \mathcal{L}}{\partial y} & = b - Ax = 0 & \Leftrightarrow \qquad Ax & = b\\
(A^\top y - c) & \perp x \ge 0 & \Leftrightarrow \qquad \text{Diag}(x)(A^\top y - c) & = 0
\end{align}
```
"""

# ╔═╡ 6f4e1705-22f2-4be6-9f93-cbaabf809e84
md"""
## IFT for linear programs

Use the KKT equalities to define the residual
```math
F((x, y), (A, b, c)) = (Ax - b, \text{Diag}(x)(A^\top y - c))
```
We have
```math
\begin{align}
K = D_1 F & = \begin{bmatrix}
	A & 0\\
	\text{Diag}(A^\top y - c) & \text{Diag}(x) A^\top
\end{bmatrix}
\end{align}
```

Assume ``K`` is invertible and the solution is strictly complementary. For each
``i``, either ``x_i > 0`` or ``c_i - (A^\top y)_i > 0``. These strict
inequalities persist locally, and complementarity keeps the other entries zero.

See [OptNet: Differentiable optimization as a layer in neural networks](https://proceedings.mlr.press/v70/amos17a.html) for a generalization to quadratic objectives.
"""

# ╔═╡ fd54bb9d-50bd-4141-957e-d89dfae1ae80
md"""
## Forward rule for the LP (JVP)

Given perturbations ``(\dot A,\dot b,\dot c)``, differentiate the two KKT equations.
```math
\begin{aligned}
A\dot x + \dot A x &= \dot b,\\
\text{Diag}(A^\top y-c)\dot x
  + \text{Diag}(x)(A^\top \dot y+\dot A^\top y-\dot c) &= 0.
\end{aligned}
```
Write ``t_{k-1}=(\dot A,\dot b,\dot c)``, ``t_k=(\dot x,\dot y)``, and
``D=\text{Diag}(x)``. Collecting the unknowns on the left gives
```math
K t_k = B t_{k-1},\qquad
B(\dot A,\dot b,\dot c)=
\begin{bmatrix}\dot b-\dot A x\\ D(\dot c-\dot A^\top y)\end{bmatrix}.
```
The forward pass first applies ``B`` to the input tangent, then solves with ``K``
to obtain ``t_k=K^{-1}B t_{k-1}``.
"""

# ╔═╡ 457eeae4-fcee-47e1-88e8-3fc026a8703b
md"""
## Reverse rule for the LP (VJP) — adjoint of the solve

The adjoint reverses the order of the forward maps.
```math
\begin{aligned}
\text{Forward:}\qquad &t_{k-1}\xrightarrow{B} B t_{k-1}
  \xrightarrow{K^{-1}} t_k,\\
\text{Reverse:}\qquad &r_k\xrightarrow{(K^{-1})^*}(u,v)
  \xrightarrow{B^*} r_{k-1}.
\end{aligned}
```
Starting from ``r_k=(\bar x,\bar y)``, the first reverse step applies
``(K^{-1})^*=(K^\top)^{-1}``. This is the solve
```math
K^\top \begin{bmatrix}u\\v\end{bmatrix}
= \begin{bmatrix}\bar x\\\bar y\end{bmatrix}.
```
"""

# ╔═╡ 5ff19f4a-c65a-4e28-b1c1-60d8d10039c4
md"""
## Reverse rule for the LP (VJP) — adjoint of the right-hand side

To apply ``B^*``, write the forward operations inside ``B`` with ``x,y,D`` fixed.
```math
p=\dot A x,\qquad M=\dot A^\top,\qquad q=My,\qquad
B t_{k-1}=(\dot b-p,\ D(\dot c-q)).
```

1. Send ``u`` through the first subtraction to get ``\bar b=u`` and ``\bar p=-u``.
2. Send ``v`` through multiplication by ``D`` to get ``w=D^\top v=Dv``.
   The second subtraction gives ``\bar c=w`` and ``\bar q=-w``.
3. With the Frobenius inner product, the adjoint of ``T\mapsto Tz`` is
   ``r\mapsto rz^\top``, and transposition is its own adjoint. The two branches
   give the following contributions to the adjoint of ``\dot A``.

```math
\begin{aligned}
p=\dot A x &: \quad \bar p x^\top=-u x^\top, \\
q=My,\ M=\dot A^\top &: \quad \bar M=\bar q y^\top,\qquad \bar M^\top=-y w^\top.
\end{aligned}
```
Add the two contributions at the shared input ``\dot A``.
```math
r_{k-1}=B^*(u,v)=(\bar A,\bar b,\bar c)=(-u x^\top-y w^\top,\ u,\ w).
```
"""

# ╔═╡ 84c60a55-0ead-4625-a08f-3091a07f04bb
md"""
## Example with two variables

```math
\min_{x\ge 0} x_2 \qquad \text{subject to } a x_1+x_2=b,\quad a,b>0.
```
The solution is ``x=(b/a,0)`` and ``y=0``. With only ``a`` and ``b`` varying,
the forward equations give ``\dot x_2=0`` and
```math
a\dot x_1=\dot b-x_1\dot a.
```
In reverse, the adjoint of division by ``a`` gives ``u=\bar x_1/a``.
Send ``u`` through ``\dot b-x_1\dot a`` using the adjoints of subtraction
and multiplication by the fixed ``x_1``.
```math
\bar a=-u x_1=-\bar x_1 b/a^2,\qquad \bar b=u=\bar x_1/a.
```
"""

# ╔═╡ b16f6225-1949-4b6d-a4b0-c5c230eb4c7f
md"## Utils"

# ╔═╡ 66a8b541-b06f-403a-a45d-23461a2c539b
import ForwardDiff, FiniteDifferences, Mooncake

# ╔═╡ cb886515-1635-43d7-82fd-a2604d1e3ad6
FiniteDifferences.central_fdm(5, 1)(my_sqrt, 2.0)

# ╔═╡ 0867ec30-4fd7-4338-9256-4a84215ad5aa
ForwardDiff.derivative(my_sqrt, 2.0)

# ╔═╡ 878bec4d-9d8a-4e92-9817-ddcd95bd8d35
import DifferentiationInterface as DI

# ╔═╡ 08c4ac83-4361-41d5-b036-789c2475ff8e
DI.derivative(my_sqrt, DI.AutoMooncake(), 2.0)

# ╔═╡ cbfc0129-9361-4edb-a467-1456a1f3aeae
begin
struct Path
    path::String
end

function imgpath(path::Path)
    file = path.path
    if !('.' in file)
        file = file * ".png"
    end
    return joinpath(joinpath(@__DIR__, "images", file))
end

function img(path::Path, args...; kws...)
    return PlutoUI.LocalResource(imgpath(path), args...)
end

struct URL
    url::String
end

function save_image(url::URL, html_attributes...; name = split(url.url, '/')[end], kws...)
    path = joinpath("cache", name)
    return PlutoTeachingTools.RobustLocalResource(url.url, path, html_attributes...), path
end

function img(url::URL, args...; kws...)
    r, _ = save_image(url, args...; kws...)
    return @htl("<a href=$(url.url)>$r</a>")
end

function img(file::String, args...; kws...)
    if startswith(file, "http")
        img(URL(file), args...; kws...)
    else
        img(Path(file), args...; kws...)
    end
end
end

# ╔═╡ b6f76d2d-3389-4dec-9aef-b7feeb7e0793
img("Blondel_Rouvet_Figure_8_3")

# ╔═╡ 9d883700-0959-4ccd-be50-9ee316a6077e
md"""## Acknowledgements and further readings

* Example from $(img("https://upload.wikimedia.org/wikipedia/commons/8/86/Google_JAX_logo.svg", :height => 16)) : [Implicit function differentiation of iterative implementations](https://docs.jax.dev/en/latest/advanced-autodiff.html#example-implicit-function-differentiation-of-iterative-implementations)
* Chapter 11 of [The Elements of Differentiable Programming book](https://diffprog.github.io/)
* See [DiffOpt.jl](https://github.com/jump-dev/DiffOpt.jl) for implicit differentiation of $(img("https://jump.dev/assets/jump-logo-with-text.svg", :height => 20)) optimization problems.
"""

# ╔═╡ 81deb227-a822-4857-a584-a51cc8ff51f4
begin
function qa(question, answer)
    return @htl("<details><summary>$question</summary>$answer</details>")
end
function _inline_html(m::Markdown.Paragraph)
    return sprint(Markdown.htmlinline, m.content)
end
function qa(question::Markdown.MD, answer)
    # `html(question)` will create `<p>` if `question.content[]` is `Markdown.Paragraph`
    # This will print the question on a new line and we don't want that:
    h = HTML(_inline_html(question.content[]))
    return qa(h, answer)
end
end

# ╔═╡ e1b83a0b-2e8f-4db6-ac2f-7a7c2ccce965
qa(md"How can we differentiate with respect to `x` ? Forward, reverse, something else ?",
md"""
* We could throw dual numbers at it and it would work, but `f` would be twice slower with dual numbers and we would need to do it as many times as the dimension of `x`.
* We could also create the expression graph to run reverse diff but the graph may be quite large as well.
* Some programs may be external libraries written in Fortran or C so we can't easily run AD through it.
* Instead, we could run the iteration through the end and once we get the pair `x, y`, we can see if there isn't a better way to find the derivative without rerunning the numerical iterations. This will be implicit differentiation.
""")

# ╔═╡ 383b3a50-ef75-4ccd-a6ea-1ddb87d6e9d2
qa(md"Can't we do something simpler using the solution of the fixed point and the fixed point equation ?", md"IFT...")

# ╔═╡ f1f1a354-cecc-4fb2-8d1e-096f51e4cf88
qa(md"**Proof sketch**", md"""
The proof of bijectivity and that ``f`` is ``C^2`` in the neighborhood of ``f(w_0)`` are in Section 11.5.3 of [The Elements of Differentiable Programming book](https://diffprog.github.io/).
The formula for ``D f^{-1}(\omega)`` is a direct consequence of the chain rule:
```math
\begin{align}
   f \circ f^{-1}(\omega) & = \omega\\
   D f(f^{-1}(\omega)) D f^{-1}(\omega) & = I.
\end{align}
```
""")

# ╔═╡ 0fc99cae-bfe4-4517-a578-453cab15d977
circle_qa = qa(md"Does that contradict the Implicit Function Theorem (IFT) ?", md"""
Let ``F(y, x) = x^2 + y^2 - 1``.
Given an initial point ``(x_0, y_0)`` with ``x_0^2 + y_0^2 = 1``,
* if ``y_0 > 0`` then IFT holds and ``y^\star(x) = y^+(x)``,
* if ``y_0 < 0`` then IFT holds and ``y^\star(x) = y^-(x)``,
* if ``y_0 = 0`` then ``D_1 F(y_0, x_0) = 2y_0 = 0`` so IFT does not hold.
""");

# ╔═╡ d701392f-0b25-4c27-989a-a61c23c41d9c
hbox([
	md"""
Implicit relation between ``x`` and ``y``:
```math
x^2 + y^2 = 1
```
Two possible explicit functions:
```math
\begin{align}
y^+(x) & = \sqrt{1 - x^2}\\
y^-(x) & = -\sqrt{1 - x^2}
\end{align}
```
$circle_qa
""",
	Div(html" ", style = Dict("flex-grow" => "1")),
	img("Blondel_Rouvet_Figure_11_3", :height => 300),
])

# ╔═╡ f22bfdc8-c25d-4844-98e3-08d05533ba56
qa(md"**Proof**", md"""
Define ``f(\lambda, w) = (\lambda, F(w, \lambda))``. The Jacobian is
```math
D f(\lambda, w)
=
\begin{bmatrix}
   I & 0\\
   D_2 F(w, \lambda) & D_1 F(w, \lambda)
\end{bmatrix}
```
By assumption, ``D_1 F(w, \lambda)`` is invertible so ``\det(D f(\lambda, w)) = \det(I)\det(D_1 F(w, \lambda)) \neq 0``.
By the inverse function theorem, the inverse of ``f`` around ``f(\lambda_0, w_0) = (\lambda_0, 0)`` is ``C^2``.
Let ``w^\star(\lambda)`` be the second component of ``f^{-1}(\lambda, 0)``: ``(\lambda, w^\star(\lambda)) = f^{-1}(\lambda, 0)``.
The Jacobian ``D w^\star(\lambda)`` is the derivative of the second component of ``f^{-1}(\lambda, 0)`` with respect to its first input so it is the block 21 in the Jacobian
```math
D f^{-1}(\lambda, 0) = \begin{bmatrix}
   \sim & \sim\\
   D w^\star(\lambda) & \sim
\end{bmatrix}
```
By the inverse function theorem
```math
D f^{-1}(\lambda, 0)
= (D f(\lambda, w))^{-1}
= \begin{bmatrix}
   I & 0\\
   D_2 F(w, \lambda) & D_1 F(w, \lambda)
\end{bmatrix}^{-1}
```
We can then use the following result:
   
> [**Schur complement**](https://en.wikipedia.org/wiki/Schur_complement): If ``A`` is an invertible matrix then for any matrices ``M, B, C, D`` of compatible dimensions:
> ```math
> M^{-1} =
> \begin{bmatrix}
> A & B\\
> C & D
> \end{bmatrix}^{-1} = \begin{bmatrix}
> \sim & \sim\\
> -(M/A)^{-1}CA^{-1} & \sim
> \end{bmatrix}
> ```
> where the *Schur complement* of the block ``A``, denoted by ``M/A``, is ``M/A=D - CA^{-1}B``.

In our case the Schur complement of the block ``I`` is ``D f(\lambda, w)/I = D_1 F(w, \lambda)``, this means that
```math
D w^\star(\lambda) = -D_1 F(w, \lambda)^{-1}D_2 F(w, \lambda).
```
""")

# ╔═╡ 528326dd-1344-4baa-9edd-5b09f63669dd
qa(md"Can we also solve the linear system with only access to the matrix-vector product of the linear map ``D_1 F(w^\star(\lambda), \lambda)`` ? (aka matrix-free inversion)", md"""
If the matrix is positive semidefinite, we can use the [Conjugate Gradient method](https://en.wikipedia.org/wiki/Conjugate_gradient_method). Otherwise, [GMRES](https://en.wikipedia.org/wiki/Generalized_minimal_residual_method) or [BiCGSTAB](https://en.wikipedia.org/wiki/Biconjugate_gradient_stabilized_method) are options.
""")

# ╔═╡ 30afb6e9-1ce0-4004-807b-dca57b789573
qa(md"Is the adjoint ``A^*`` always invertible ?", md"""
As ``\mathcal{X}`` and ``\mathcal{Y}`` have the same dimension, this is equivalent to
the ``\mathrm{Ker}(A^*) = \{0\}``. Consider an arbitrary ``y \in \text{Ker}(A^*)``.
Since ``A^*(y) = 0``, for all ``x \in \mathcal{X}``, we have
```math
\begin{align}
   \langle x, A^*(y) \rangle & = 0\\
   \langle A(x), y \rangle & = 0
\end{align}
```
As this is true for all ``x``, this is true in particular for ``x = A^{-1}(y)`` hence we have ``\langle y, y \rangle`` hence ``y = 0``.
""")

# ╔═╡ 877c563a-2ce3-4f97-9746-7d8329c0178a
qa(md"Is the adjoint of the inverse equal to the inverse of the adjoint ?",
  md"""
For arbitrary ``r, t``, we have
```math
\begin{align}
\langle (A^{-1})^*r, t\rangle
&= \langle r, A^{-1} t\rangle\\
&= \langle A^*(A^*)^{-1} r, A^{-1} t \rangle\\
&= \langle (A^*)^{-1} r, AA^{-1} t\rangle\\
&= \langle (A^*)^{-1} r, t\rangle.
\end{align}
```
Since ``r, t`` are arbitrary, we have ``(A^{-1})^* = (A^*)^{-1}``.
""")

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
DifferentiationInterface = "a0c0ee7d-e4b9-4e03-894e-1c5f64a51d63"
FiniteDifferences = "26cc04aa-876d-5657-8c51-4c34ba976000"
ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
HypertextLiteral = "ac1192a8-f4b3-4bfe-ba22-af5b92cd3ab2"
LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
Mooncake = "da2b9cff-9c12-43a0-ae48-6db2b0edb7d6"
PlutoTeachingTools = "661c6b06-c737-4d37-b85c-46df65de6f69"
PlutoUI = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
RowEchelon = "af85af4c-bcd5-5d23-b03a-a909639aa875"

[compat]
DifferentiationInterface = "~0.7.21"
FiniteDifferences = "~0.12.34"
ForwardDiff = "~1.4.6"
HypertextLiteral = "~1.0.0"
Mooncake = "~0.5.57"
PlutoTeachingTools = "~0.4.7"
PlutoUI = "~0.7.83"
RowEchelon = "~0.2.1"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.13.4"
manifest_format = "2.1"
project_hash = "c18f35c2b8f8f864aed11dbfb96614f56e09388c"

[[deps.ADTypes]]
deps = ["PrecompileTools"]
git-tree-sha1 = "629de23e1c16911b439dabd2303c08af9575b226"
registries = "General"
uuid = "47edcb42-4c32-4615-8424-f2b9edc5f35b"
version = "1.24.0"

    [deps.ADTypes.extensions]
    ADTypesChainRulesCoreExt = "ChainRulesCore"
    ADTypesConstructionBaseExt = "ConstructionBase"
    ADTypesEnzymeCoreExt = "EnzymeCore"

    [deps.ADTypes.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ConstructionBase = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
    EnzymeCore = "f151be2c-9106-41f4-ab19-57ee4f262869"

[[deps.AbstractPlutoDingetjes]]
git-tree-sha1 = "e71ee7b4aa06b045259a7d6101e1cb45ad140bce"
registries = "General"
uuid = "6e696c72-6542-2067-7265-42206c756150"
version = "1.4.1"

[[deps.ArgTools]]
uuid = "0dad84c5-d112-42e6-8d28-ef12dabb789f"
version = "1.1.2"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"
version = "1.11.0"

[[deps.Base64]]
uuid = "2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"
version = "1.11.0"

[[deps.ChainRulesCore]]
deps = ["Compat", "LinearAlgebra"]
git-tree-sha1 = "12177ad6b3cad7fd50c8b3825ce24a99ad61c18f"
registries = "General"
uuid = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
version = "1.26.1"
weakdeps = ["SparseArrays"]

    [deps.ChainRulesCore.extensions]
    ChainRulesCoreSparseArraysExt = "SparseArrays"

[[deps.ColorTypes]]
deps = ["FixedPointNumbers", "Random"]
git-tree-sha1 = "67e11ee83a43eb71ddc950302c53bf33f0690dfe"
registries = "General"
uuid = "3da002f7-5984-5a60-b8a6-cbb66c0b333f"
version = "0.12.1"
weakdeps = ["StyledStrings"]

    [deps.ColorTypes.extensions]
    StyledStringsExt = "StyledStrings"

[[deps.CommonSubexpressions]]
deps = ["MacroTools"]
git-tree-sha1 = "cda2cfaebb4be89c9084adaca7dd7333369715c5"
registries = "General"
uuid = "bbf7d656-a473-5ed7-a52c-81e309532950"
version = "0.3.1"

[[deps.Compat]]
deps = ["TOML", "UUIDs"]
git-tree-sha1 = "9d8a54ce4b17aa5bdce0ea5c34bc5e7c340d16ad"
registries = "General"
uuid = "34da2185-b29b-5c13-b0c7-acf172513d20"
version = "4.18.1"
weakdeps = ["Dates", "LinearAlgebra"]

    [deps.Compat.extensions]
    CompatLinearAlgebraExt = "LinearAlgebra"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.5.5+2"

[[deps.Dates]]
deps = ["Printf"]
uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"
version = "1.11.0"

[[deps.DiffResults]]
deps = ["StaticArraysCore"]
git-tree-sha1 = "782dd5f4561f5d267313f23853baaaa4c52ea621"
registries = "General"
uuid = "163ba53b-c6d8-5494-b064-1a9d43ac40c5"
version = "1.1.0"

[[deps.DiffRules]]
deps = ["IrrationalConstants", "LogExpFunctions", "NaNMath", "Random", "SpecialFunctions"]
git-tree-sha1 = "79a2aca180a85c690c58a020d47b426954b590f8"
registries = "General"
uuid = "b552c78f-8df3-52c6-915a-8e097449b14b"
version = "1.16.0"

[[deps.DifferentiationInterface]]
deps = ["ADTypes", "LinearAlgebra"]
git-tree-sha1 = "0693d8b0a4608ff289d228ab4c598df5894845cd"
registries = "General"
uuid = "a0c0ee7d-e4b9-4e03-894e-1c5f64a51d63"
version = "0.7.21"

    [deps.DifferentiationInterface.extensions]
    DifferentiationInterfaceChainRulesCoreExt = "ChainRulesCore"
    DifferentiationInterfaceDiffractorExt = "Diffractor"
    DifferentiationInterfaceEnzymeExt = ["EnzymeCore", "Enzyme"]
    DifferentiationInterfaceFastDifferentiationExt = "FastDifferentiation"
    DifferentiationInterfaceFiniteDiffExt = "FiniteDiff"
    DifferentiationInterfaceFiniteDifferencesExt = "FiniteDifferences"
    DifferentiationInterfaceForwardDiffExt = ["ForwardDiff", "DiffResults"]
    DifferentiationInterfaceGPUArraysCoreExt = ["GPUArraysCore", "Adapt"]
    DifferentiationInterfaceGTPSAExt = "GTPSA"
    DifferentiationInterfaceHyperHessiansExt = "HyperHessians"
    DifferentiationInterfaceMooncakeExt = "Mooncake"
    DifferentiationInterfacePolyesterForwardDiffExt = ["PolyesterForwardDiff", "ForwardDiff", "DiffResults"]
    DifferentiationInterfaceReverseDiffExt = ["ReverseDiff", "DiffResults"]
    DifferentiationInterfaceSparseArraysExt = "SparseArrays"
    DifferentiationInterfaceSparseConnectivityTracerExt = "SparseConnectivityTracer"
    DifferentiationInterfaceSparseMatrixColoringsExt = "SparseMatrixColorings"
    DifferentiationInterfaceStaticArraysExt = "StaticArrays"
    DifferentiationInterfaceSymbolicsExt = "Symbolics"
    DifferentiationInterfaceTrackerExt = "Tracker"
    DifferentiationInterfaceZygoteExt = ["Zygote", "ForwardDiff"]

    [deps.DifferentiationInterface.weakdeps]
    Adapt = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    DiffResults = "163ba53b-c6d8-5494-b064-1a9d43ac40c5"
    Diffractor = "9f5e2b26-1114-432f-b630-d3fe2085c51c"
    Enzyme = "7da242da-08ed-463a-9acd-ee780be4f1d9"
    EnzymeCore = "f151be2c-9106-41f4-ab19-57ee4f262869"
    FastDifferentiation = "eb9bf01b-bf85-4b60-bf87-ee5de06c00be"
    FiniteDiff = "6a86dc24-6348-571c-b903-95158fe2bd41"
    FiniteDifferences = "26cc04aa-876d-5657-8c51-4c34ba976000"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    GPUArraysCore = "46192b85-c4d5-4398-a991-12ede77f4527"
    GTPSA = "b27dd330-f138-47c5-815b-40db9dd9b6e8"
    HyperHessians = "06b494a0-c8e0-40cc-ad32-d99506a00a6c"
    Mooncake = "da2b9cff-9c12-43a0-ae48-6db2b0edb7d6"
    PolyesterForwardDiff = "98d1487c-24ca-40b6-b7ab-df2af84e126b"
    ReverseDiff = "37e2e3b7-166d-5795-8a7a-e32c996b4267"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    SparseConnectivityTracer = "9f842d2f-2579-4b1d-911e-f412cf18a3f5"
    SparseMatrixColorings = "0a514795-09f3-496d-8182-132a7b665d35"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"
    Symbolics = "0c5d862f-8b57-4792-8d23-62f2024744c7"
    Tracker = "9f7883ad-71c0-57eb-9f7f-b5c9e6d3789c"
    Zygote = "e88e6eb3-aa80-5325-afca-941959d7151f"

[[deps.DispatchDoctor]]
deps = ["MacroTools", "Preferences"]
git-tree-sha1 = "278d0120d7c22ef36bd8d22f349868d6a782a949"
registries = "General"
uuid = "8d63f2c5-f18a-4cf2-ba9d-b3f60fc568c8"
version = "0.4.29"

    [deps.DispatchDoctor.extensions]
    DispatchDoctorChainRulesCoreExt = "ChainRulesCore"
    DispatchDoctorEnzymeCoreExt = "EnzymeCore"

    [deps.DispatchDoctor.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    EnzymeCore = "f151be2c-9106-41f4-ab19-57ee4f262869"

[[deps.DocStringExtensions]]
git-tree-sha1 = "7442a5dfe1ebb773c29cc2962a8980f47221d76c"
registries = "General"
uuid = "ffbed154-4ef7-542d-bbb7-c09d3a79fcae"
version = "0.9.5"

[[deps.Downloads]]
deps = ["ArgTools", "FileWatching", "LibCURL", "NetworkOptions"]
uuid = "f43a241f-c20a-4ad4-852c-f6b1247861c6"
version = "1.7.0"

[[deps.ExprTools]]
git-tree-sha1 = "d2e49e7efd29719d6f28b891b0e0e159daa9d2b4"
registries = "General"
uuid = "e2ba6199-217a-4e67-a87a-7c52f15ade04"
version = "0.1.11"

[[deps.FileWatching]]
uuid = "7b1f6079-737a-58dc-b8bc-7a2ca5c1b5ee"
version = "1.11.0"

[[deps.FiniteDifferences]]
deps = ["ChainRulesCore", "LinearAlgebra", "Printf", "Random", "Richardson", "SparseArrays", "StaticArrays"]
git-tree-sha1 = "9321ce3c7720252efe0d2a8046c9a4498a5c9880"
registries = "General"
uuid = "26cc04aa-876d-5657-8c51-4c34ba976000"
version = "0.12.34"

[[deps.FixedPointNumbers]]
deps = ["Random", "Statistics"]
git-tree-sha1 = "59af96b98217c6ef4ae0dfe065ac7c20831d1a84"
registries = "General"
uuid = "53c48c17-4a7d-5ca2-90c5-79b7896eea93"
version = "0.8.6"

[[deps.Format]]
git-tree-sha1 = "9c68794ef81b08086aeb32eeaf33531668d5f5fc"
registries = "General"
uuid = "1fa38f19-a742-5d3f-a2b9-30dd87b9d5f8"
version = "1.3.7"

[[deps.ForwardDiff]]
deps = ["CommonSubexpressions", "DiffResults", "DiffRules", "LinearAlgebra", "LogExpFunctions", "NaNMath", "Preferences", "Printf", "Random", "SpecialFunctions"]
git-tree-sha1 = "3b0f72e2ffef1a139ac450725c9ecd01c0a3c050"
registries = "General"
uuid = "f6369f11-7733-5829-9624-2563aa707210"
version = "1.4.6"
weakdeps = ["StaticArrays"]

    [deps.ForwardDiff.extensions]
    ForwardDiffStaticArraysExt = "StaticArrays"

[[deps.Ghostscript_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Zlib_jll"]
git-tree-sha1 = "38044a04637976140074d0b0621c1edf0eb531fd"
registries = "General"
uuid = "61579ee1-b43e-5ca0-a5da-69d92c66a64b"
version = "9.55.1+0"

[[deps.Hyperscript]]
deps = ["Test"]
git-tree-sha1 = "179267cfa5e712760cd43dcae385d7ea90cc25a4"
registries = "General"
uuid = "47d2ed2b-36de-50cf-bf87-49c2cf4b8b91"
version = "0.0.5"

[[deps.HypertextLiteral]]
deps = ["Tricks"]
git-tree-sha1 = "d1a86724f81bcd184a38fd284ce183ec067d71a0"
registries = "General"
uuid = "ac1192a8-f4b3-4bfe-ba22-af5b92cd3ab2"
version = "1.0.0"

[[deps.IOCapture]]
deps = ["Logging", "Random"]
git-tree-sha1 = "0ee181ec08df7d7c911901ea38baf16f755114dc"
registries = "General"
uuid = "b5f81e59-6552-4d32-b1f0-c071b021bf89"
version = "1.0.0"

[[deps.InteractiveUtils]]
deps = ["Markdown"]
uuid = "b77e0a4c-d291-57a0-90e8-8db25a27a240"
version = "1.11.0"

[[deps.IrrationalConstants]]
git-tree-sha1 = "b2d91fe939cae05960e760110b328288867b5758"
registries = "General"
uuid = "92d709cd-6900-40b7-9082-c6be49f344b6"
version = "0.2.6"

[[deps.JLLWrappers]]
deps = ["Artifacts", "Preferences"]
git-tree-sha1 = "7204148362dafe5fe6a273f855b8ccbe4df8173e"
registries = "General"
uuid = "692b3bcd-3c85-4b1f-b108-f13ce0eb3210"
version = "1.8.0"

[[deps.JpegTurbo_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "037babc10853eeb8e585418922246cb97b8e5b74"
registries = "General"
uuid = "aacddb02-875f-59d6-b918-886e6ef4fbf8"
version = "3.2.0+1"

[[deps.JuliaSyntaxHighlighting]]
deps = ["StyledStrings"]
uuid = "ac6e5ff7-fb65-4e79-a425-ec3bc9c03011"
version = "1.12.0"

[[deps.LaTeXStrings]]
git-tree-sha1 = "f88f3ccef05a6a72a0cf0ed417c8fd68530f4ab2"
registries = "General"
uuid = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
version = "1.4.1"

[[deps.Latexify]]
deps = ["Format", "Ghostscript_jll", "InteractiveUtils", "LaTeXStrings", "MacroTools", "Markdown", "OrderedCollections", "Requires"]
git-tree-sha1 = "df7566479bd64f20bd16b09960145e70160ffb3b"
registries = "General"
uuid = "23fbe1c1-3f47-55db-b15f-69d7ec21a316"
version = "0.16.12"

    [deps.Latexify.extensions]
    DataFramesExt = "DataFrames"
    SparseArraysExt = "SparseArrays"
    SymEngineExt = "SymEngine"
    TectonicExt = "tectonic_jll"

    [deps.Latexify.weakdeps]
    DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    SymEngine = "123dc426-2d89-5057-bbad-38513e3affd8"
    tectonic_jll = "d7dd28d6-a5e6-559c-9131-7eb760cdacc5"

[[deps.LibCURL]]
deps = ["LibCURL_jll", "MozillaCACerts_jll"]
uuid = "b27032c2-a3e7-50c8-80cd-2d36dbcbfd21"
version = "1.0.0"

[[deps.LibCURL_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "LibSSH2_jll", "Libdl", "OpenSSL_jll", "Zlib_jll", "Zstd_jll", "nghttp2_jll"]
uuid = "deac9b47-8bc7-5906-a0fe-35ac56dc84c0"
version = "8.22.0+0"

[[deps.LibSSH2_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl", "OpenSSL_jll", "Zlib_jll"]
uuid = "29816b5a-b9ab-546f-933c-edad1886dfa8"
version = "1.11.104+0"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"
version = "1.11.0"

[[deps.LinearAlgebra]]
deps = ["Libdl", "OpenBLAS_jll", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
version = "1.13.0"

[[deps.LogExpFunctions]]
deps = ["DocStringExtensions", "IrrationalConstants", "LinearAlgebra"]
git-tree-sha1 = "bba2d9aa057d8f126415de240573e86a8f39d2a1"
registries = "General"
uuid = "2ab3a3ac-af41-5b50-aa03-7779005ae688"
version = "1.0.1"

    [deps.LogExpFunctions.extensions]
    LogExpFunctionsChainRulesCoreExt = "ChainRulesCore"
    LogExpFunctionsChangesOfVariablesExt = "ChangesOfVariables"
    LogExpFunctionsInverseFunctionsExt = "InverseFunctions"

    [deps.LogExpFunctions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ChangesOfVariables = "9e997f8a-9a97-42d5-a9f1-ce6bfc15e2c0"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"

[[deps.Logging]]
uuid = "56ddb016-857b-54e1-b83d-db4d58db5568"
version = "1.11.0"

[[deps.MIMEs]]
git-tree-sha1 = "c64d943587f7187e751162b3b84445bbbd79f691"
registries = "General"
uuid = "6c6e2e6c-3030-632d-7369-2d6c69616d65"
version = "1.1.0"

[[deps.MacroTools]]
git-tree-sha1 = "1e0228a030642014fe5cfe68c2c0a818f9e3f522"
registries = "General"
uuid = "1914dd2f-81c6-5fcd-8719-6d5c9610ff09"
version = "0.5.16"

[[deps.Markdown]]
deps = ["Base64", "JuliaSyntaxHighlighting", "StyledStrings"]
uuid = "d6f4376e-aef5-505a-96c1-9c027394607a"
version = "1.11.0"

[[deps.MistyClosures]]
git-tree-sha1 = "d1a692e293c2a0dc8fda79c04cad60582f3d4de3"
registries = "General"
uuid = "dbe65cb8-6be2-42dd-bbc5-4196aaced4f4"
version = "2.1.0"

[[deps.Mooncake]]
deps = ["ADTypes", "ChainRulesCore", "DispatchDoctor", "ExprTools", "LinearAlgebra", "MistyClosures", "PrecompileTools", "Random", "Test"]
git-tree-sha1 = "04caf02b879ddffc806930036d694fe28da568ff"
registries = "General"
uuid = "da2b9cff-9c12-43a0-ae48-6db2b0edb7d6"
version = "0.5.57"

    [deps.Mooncake.extensions]
    MooncakeAllocCheckExt = "AllocCheck"
    MooncakeBFloat16sExt = "BFloat16s"
    MooncakeCUDAExt = ["CUDA", "Statistics"]
    MooncakeChainRulesExt = "ChainRules"
    MooncakeDistancesExt = "Distances"
    MooncakeDistributionsExt = "Distributions"
    MooncakeDynamicExpressionsExt = "DynamicExpressions"
    MooncakeFluxExt = "Flux"
    MooncakeFunctionWrappersExt = "FunctionWrappers"
    MooncakeJETExt = "JET"
    MooncakeLogExpFunctionsExt = "LogExpFunctions"
    MooncakeLuxLibExt = ["LuxLib", "MLDataDevices", "Static"]
    MooncakeLuxLibNNlibExt = ["LuxLib", "NNlib"]
    MooncakeLuxLibSLEEFPiratesExtension = ["LuxLib", "SLEEFPirates"]
    MooncakeNNlibExt = ["NNlib", "LinearAlgebra"]
    MooncakeSpecialFunctionsExt = "SpecialFunctions"
    MooncakecuDNNExt = ["CUDA", "cuDNN"]

    [deps.Mooncake.weakdeps]
    AllocCheck = "9b6a8646-10ed-4001-bbdc-1d2f46dfbb1a"
    BFloat16s = "ab4f0b2a-ad5b-11e8-123f-65d77653426b"
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    ChainRules = "082447d4-558c-5d27-93f4-14fc19e9eca2"
    Distances = "b4f34e82-e78d-54a5-968a-f98e89d6e8f7"
    Distributions = "31c24e10-a181-5473-b8eb-7969acd0382f"
    DynamicExpressions = "a40a106e-89c9-4ca8-8020-a735e8728b6b"
    Flux = "587475ba-b771-5e3f-ad9e-33799f191a9c"
    FunctionWrappers = "069b7b12-0de2-55c6-9aab-29f3d0a68a2e"
    GPUArraysCore = "46192b85-c4d5-4398-a991-12ede77f4527"
    JET = "c3a54625-cd67-489e-a8e7-0a5a0ff4e31b"
    LogExpFunctions = "2ab3a3ac-af41-5b50-aa03-7779005ae688"
    LuxLib = "82251201-b29d-42c6-8e01-566dec8acb11"
    MLDataDevices = "7e8f7934-dd98-4c1a-8fe8-92b47a384d40"
    NNlib = "872c559c-99b0-510c-b3b7-b6c96a88d5cd"
    SLEEFPirates = "476501e8-09a2-5ece-8869-fb82de89a1fa"
    SpecialFunctions = "276daf66-3868-5448-9aa4-cd146d93841b"
    Static = "aedffcd0-7271-4cad-89d0-dc628f76c6d3"
    Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
    cuDNN = "02a925ec-e4fe-4b08-9a7e-0d78e3d38ccd"

[[deps.MozillaCACerts_jll]]
uuid = "14a3606d-f60d-562e-9121-12d972cd8159"
version = "2026.11.5"

[[deps.NaNMath]]
deps = ["OpenLibm_jll"]
git-tree-sha1 = "dbd2e8cd2c1c27f0b584f6661b4309609c5a685e"
registries = "General"
uuid = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
version = "1.1.4"

[[deps.NetworkOptions]]
uuid = "ca575930-c2e3-43a9-ace4-1e988b2c1908"
version = "1.3.0"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.30+1"

[[deps.OpenLibm_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "05823500-19ac-5b8b-9628-191a04bc5112"
version = "0.8.7+0"

[[deps.OpenSSL_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "458c3c95-2e84-50aa-8efc-19380b2a3a95"
version = "3.5.8+0"

[[deps.OpenSpecFun_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1346c9208249809840c91b26703912dff463d335"
registries = "General"
uuid = "efe28fd5-8261-553b-a9e1-b2916fc3738e"
version = "0.5.6+0"

[[deps.OrderedCollections]]
git-tree-sha1 = "05f45c2e0de6259db764adbfd2f1dc6d3f8de13c"
registries = "General"
uuid = "bac558e1-5e72-5ebc-8fee-abe8a469f55d"
version = "2.0.1"

[[deps.PlutoTeachingTools]]
deps = ["Downloads", "HypertextLiteral", "Latexify", "Markdown", "PlutoUI"]
git-tree-sha1 = "90b41ced6bacd8c01bd05da8aed35c5458891749"
registries = "General"
uuid = "661c6b06-c737-4d37-b85c-46df65de6f69"
version = "0.4.7"

[[deps.PlutoUI]]
deps = ["AbstractPlutoDingetjes", "Base64", "ColorTypes", "Dates", "Downloads", "FixedPointNumbers", "Hyperscript", "HypertextLiteral", "IOCapture", "InteractiveUtils", "Logging", "MIMEs", "Markdown", "Random", "Reexport", "URIs", "UUIDs"]
git-tree-sha1 = "e189d0623e7ce9c37389bac17e80aac3b0302e75"
registries = "General"
uuid = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
version = "0.7.83"

[[deps.PrecompileTools]]
deps = ["Preferences"]
git-tree-sha1 = "edbeefc7a4889f528644251bdb5fc9ab5348bc2c"
registries = "General"
uuid = "aea7be01-6a6a-4083-8856-8a6e6704d82a"
version = "1.3.4"

[[deps.Preferences]]
deps = ["TOML"]
git-tree-sha1 = "5005266de4bfe50e53ff44a5cb5c540b6e47a254"
registries = "General"
uuid = "21216c6a-2e73-6563-6e65-726566657250"
version = "1.6.0"

[[deps.Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"
version = "1.11.0"

[[deps.Random]]
deps = ["SHA"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
version = "1.11.0"

[[deps.Reexport]]
git-tree-sha1 = "45e428421666073eab6f2da5c9d310d99bb12f9b"
registries = "General"
uuid = "189a3867-3050-52da-a836-e630ba90ab69"
version = "1.2.2"

[[deps.Requires]]
deps = ["UUIDs"]
git-tree-sha1 = "62389eeff14780bfe55195b7204c0d8738436d64"
registries = "General"
uuid = "ae029012-a4dd-5104-9daa-d747884805df"
version = "1.3.1"

[[deps.Richardson]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "f153282474ad4dc2d3bdebcce810a5e40e757924"
registries = "General"
uuid = "708f8203-808e-40c0-ba2d-98a6953ed40d"
version = "1.4.3"

[[deps.RowEchelon]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "f479526c4f6efcbf01e7a8f4223d62cfe801c974"
registries = "General"
uuid = "af85af4c-bcd5-5d23-b03a-a909639aa875"
version = "0.2.1"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "1.0.0"

[[deps.Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"
version = "1.11.0"

[[deps.SparseArrays]]
deps = ["Libdl", "LinearAlgebra", "Random", "Serialization", "SuiteSparse_jll"]
uuid = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
version = "1.13.0"

[[deps.SpecialFunctions]]
deps = ["IrrationalConstants", "LogExpFunctions", "OpenLibm_jll", "OpenSpecFun_jll"]
git-tree-sha1 = "429071b23f4c9a13fb6582f807cc2ef454082408"
registries = "General"
uuid = "276daf66-3868-5448-9aa4-cd146d93841b"
version = "2.9.0"
weakdeps = ["ChainRulesCore"]

    [deps.SpecialFunctions.extensions]
    SpecialFunctionsChainRulesCoreExt = "ChainRulesCore"

[[deps.StaticArrays]]
deps = ["LinearAlgebra", "PrecompileTools", "Random", "StaticArraysCore"]
git-tree-sha1 = "e206cf4850fd7ac4255ffd2b98922f563e18ac53"
registries = "General"
uuid = "90137ffa-7385-5640-81b9-e52037218182"
version = "1.9.20"
weakdeps = ["ChainRulesCore", "Statistics"]

    [deps.StaticArrays.extensions]
    StaticArraysChainRulesCoreExt = "ChainRulesCore"
    StaticArraysStatisticsExt = "Statistics"

[[deps.StaticArraysCore]]
git-tree-sha1 = "6ab403037779dae8c514bad259f32a447262455a"
registries = "General"
uuid = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
version = "1.4.4"

[[deps.Statistics]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "e2b53ce13a53367e96601081e33d34746b571bad"
registries = "General"
uuid = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
version = "1.11.5"
weakdeps = ["SparseArrays"]

    [deps.Statistics.extensions]
    SparseArraysExt = ["SparseArrays"]

[[deps.StyledStrings]]
uuid = "f489334b-da3d-4c2e-b8f0-e476e12c162b"
version = "1.11.0"

[[deps.SuiteSparse_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl", "libblastrampoline_jll"]
uuid = "bea87d4a-7f5b-5778-9afe-8cc45184846c"
version = "7.10.1+0"

[[deps.TOML]]
deps = ["Dates"]
uuid = "fa267f1f-6049-4f14-aa54-33bafae1ed76"
version = "1.0.3"

[[deps.Test]]
deps = ["InteractiveUtils", "Logging", "Random", "Serialization"]
uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
version = "1.11.0"

[[deps.Tricks]]
git-tree-sha1 = "311349fd1c93a31f783f977a71e8b062a57d4101"
registries = "General"
uuid = "410a4b4d-49e4-4fbc-ab6d-cb71b17b3775"
version = "0.1.13"

[[deps.URIs]]
git-tree-sha1 = "908fec9df6c5de98548ead82a468c95ccf6cd263"
registries = "General"
uuid = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"
version = "1.7.0"

[[deps.UUIDs]]
deps = ["Random", "SHA"]
uuid = "cf7118a7-6976-5b1a-9a39-7adc72f591a4"
version = "1.11.0"

[[deps.Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"
version = "1.11.0"

[[deps.Zlib_jll]]
deps = ["Libdl"]
uuid = "83775a58-1f1d-513f-b197-d71354ab007a"
version = "1.3.2+0"

[[deps.Zstd_jll]]
deps = ["CompilerSupportLibraries_jll", "Libdl"]
uuid = "3161d3a3-bdf6-5164-811a-617609db77b4"
version = "1.5.7+1"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.15.0+0"

[[deps.nghttp2_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "8e850ede-7688-5339-a07c-302acd2aaf8d"
version = "1.70.0+0"

[registries.General]
url = "https://github.com/JuliaRegistries/General.git"
uuid = "23338594-aafe-5451-b93e-139f81909106"
"""

# ╔═╡ Cell order:
# ╟─40baa108-eb68-433f-9917-ac334334f198
# ╟─d6797e7b-fa78-4366-b88f-9925f72a5d0f
# ╟─e1b83a0b-2e8f-4db6-ac2f-7a7c2ccce965
# ╟─d907c5d7-f517-467a-a840-f94868ad7680
# ╠═5c39f536-346c-48bd-a3c7-acaefb849b9f
# ╠═a73e6557-9fed-4a1e-9e8e-c67e500eba5b
# ╠═abee47e4-1b75-4466-908a-e14113b181ab
# ╟─23049939-1b3a-4328-b159-99c3f1470e39
# ╠═cb886515-1635-43d7-82fd-a2604d1e3ad6
# ╠═0867ec30-4fd7-4338-9256-4a84215ad5aa
# ╠═08c4ac83-4361-41d5-b036-789c2475ff8e
# ╟─383b3a50-ef75-4ccd-a6ea-1ddb87d6e9d2
# ╟─c9603b16-113b-4e05-8517-d814b0879ab8
# ╟─b23a4c1d-cf35-42e6-b286-7fbcdddfd424
# ╟─f1f1a354-cecc-4fb2-8d1e-096f51e4cf88
# ╟─2b30ae9e-e537-4ad1-a25e-570709c7d517
# ╟─0b091706-da13-41f8-9852-4fa685a0fa95
# ╟─d701392f-0b25-4c27-989a-a61c23c41d9c
# ╟─0fc99cae-bfe4-4517-a578-453cab15d977
# ╟─c1efb93f-efd8-487a-94d2-aa7ecedb61b8
# ╟─f22bfdc8-c25d-4844-98e3-08d05533ba56
# ╟─114b2603-81da-4a5c-baa1-4d95f456aeb3
# ╟─bb4e1c20-1d24-494a-82ae-433e8ba56110
# ╟─b6f76d2d-3389-4dec-9aef-b7feeb7e0793
# ╟─0fc437e3-37cc-4905-8bf9-3e8b9155d6e8
# ╟─e9fd46e4-78ce-4cba-b20f-1c997c80e842
# ╠═fa019742-c473-4f1d-86ce-a795edbd1f92
# ╠═d0c4b33b-63e2-49dd-aff2-d9bd1bbb4661
# ╟─1de5d608-dc91-4f4a-995b-3dcfad38b81c
# ╠═c3b59d62-144e-4541-9007-19187f2fea1c
# ╟─64c4e42c-e444-44f1-8318-befed7d11bb5
# ╟─17f3594f-b568-416f-9a19-38bfd4d99dd0
# ╟─6f8714a1-1372-42f4-9b51-da93ef2ed4c9
# ╟─528326dd-1344-4baa-9edd-5b09f63669dd
# ╟─a04eac07-1aea-435a-b414-0bc42c5dfeb4
# ╟─52d90a6c-9a9e-4aeb-8305-e843330f2a74
# ╟─b19451b4-2a9e-4c25-888e-d72a13eb7589
# ╟─f369cf71-6eea-4aaa-b75d-79c2629ce88e
# ╟─30afb6e9-1ce0-4004-807b-dca57b789573
# ╟─877c563a-2ce3-4f97-9746-7d8329c0178a
# ╟─ea41e038-21d8-4321-bc17-25eab0a8cbb2
# ╟─10ca4307-929a-4e5f-942b-5d6c0e28e2be
# ╟─6f4e1705-22f2-4be6-9f93-cbaabf809e84
# ╟─fd54bb9d-50bd-4141-957e-d89dfae1ae80
# ╟─457eeae4-fcee-47e1-88e8-3fc026a8703b
# ╟─5ff19f4a-c65a-4e28-b1c1-60d8d10039c4
# ╟─84c60a55-0ead-4625-a08f-3091a07f04bb
# ╟─9d883700-0959-4ccd-be50-9ee316a6077e
# ╟─b16f6225-1949-4b6d-a4b0-c5c230eb4c7f
# ╠═f1ba3d3c-d0a5-4290-ab73-9ce34bd5e5f6
# ╠═66a8b541-b06f-403a-a45d-23461a2c539b
# ╠═878bec4d-9d8a-4e92-9817-ddcd95bd8d35
# ╠═64250438-9ba6-44f7-b4a0-fcd5d72f05e5
# ╟─cbfc0129-9361-4edb-a467-1456a1f3aeae
# ╠═81deb227-a822-4857-a584-a51cc8ff51f4
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002
