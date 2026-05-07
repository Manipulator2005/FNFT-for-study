"""
Полиномы матрицы перехода `Z(z)` для трёх схем (без перехода к `w`):

* `Pade3` — экспоненциальная схема 6-го порядка (формулы (65)–(67)) и Padé-пара `c₃, s₃` (69).
* `Pade4` — та же `Z`-матрица + Padé-пара `c₄, s₄` (70).
* `Cayley` — каноническое преобразование Кэли (формулы (71)–(73)) и Padé-пара `c₁, s₁` (74).

Каждая функция возвращает `NamedTuple`:

* `Z11, Z12, Z21, Z22` — полиномы матрицы `Z` от `z` (восходящий порядок коэффициентов);
* `λ` — полином от `z`, равный `λ²(z) = -det Z = Z₁₁² + Z₁₂·Z₂₁` (так как `Z₂₂ = -Z₁₁`);
* `c, s, d` — полиномы от `z` после подстановки `λ² → λ(z)`:
  числитель `c_n(λ)`, числитель `s_n(λ)/λ` и общий знаменатель из формул (69), (70), (74).
  Тогда `T(z) = (c·σ₀ + s·Z(z)) / d`.
"""
module SchemesZ

export Pade3, Pade4, Cayley, substitute_z_to_w

@inline function poly_const(c::Complex{T}) where {T <: AbstractFloat}
	Complex{T}[c]
end

@inline function poly_scale(p::Vector{Complex{T}}, α::Complex{T}) where {T <: AbstractFloat}
	out = similar(p)
	@inbounds for i in eachindex(p)
		out[i] = α * p[i]
	end
	return out
end

@inline function poly_neg(p::Vector{Complex{T}}) where {T <: AbstractFloat}
	poly_scale(p, Complex{T}(-1))
end

function poly_add(a::Vector{Complex{T}}, b::Vector{Complex{T}}) where {T <: AbstractFloat}
	n = max(length(a), length(b))
	c = zeros(Complex{T}, n)
	@inbounds for i in eachindex(a)
		c[i] += a[i]
	end
	@inbounds for i in eachindex(b)
		c[i] += b[i]
	end
	return c
end

function poly_mul(a::Vector{Complex{T}}, b::Vector{Complex{T}}) where {T <: AbstractFloat}
	c = zeros(Complex{T}, length(a) + length(b) - 1)
	@inbounds for j in eachindex(b)
		bj = b[j]
		for i in eachindex(a)
			c[i + j - 1] += a[i] * bj
		end
	end
	return c
end

@inline function poly_axes(::Type{T}, deg::Int) where {T <: AbstractFloat}
	zeros(Complex{T}, deg + 1)
end

"""Полином `c₀ + c₁·z + ⋯ + c_d·z^d` из набора коэффициентов в восходящем порядке."""
@inline function poly_from_coeffs(coeffs::Vector{Complex{T}}) where {T <: AbstractFloat}
	copy(coeffs)
end

@inline function _λsq_from_Z11_Z12_Z21(
	Z11::Vector{Complex{T}},
	Z12::Vector{Complex{T}},
	Z21::Vector{Complex{T}},
) where {T <: AbstractFloat}
	# Для traceless `Z` (Z₂₂ = −Z₁₁) имеем λ² = −det Z = Z₁₁² + Z₁₂·Z₂₁.
	poly_add(poly_mul(Z11, Z11), poly_mul(Z12, Z21))
end

"""
`Pade3(q, q1, q2, q3, q4, r, r1, r2, r3, r4)` — формулы (65)–(67), (69).

Аргументы — **безразмерные** величины (Medvedev 2020):
`q̃ = τ·q`, `q̃^(k) = τ^(k+1)·∂_t^k q` (производные по `s = (t-t_0)/τ`).
Аналогично для `r`. После «удаления тильды» (раздел 3 статьи) переменные
обозначаются просто `q`, `q^(k)`, `r`, `r^(k)`.
"""
function Pade3(
	q::Complex{T}, q1::Complex{T}, q2::Complex{T}, q3::Complex{T}, q4::Complex{T},
	r::Complex{T}, r1::Complex{T}, r2::Complex{T}, r3::Complex{T}, r4::Complex{T},
) where {T <: AbstractFloat}
	Z11, Z12, Z21, Z22 = _Z_pade(q, q1, q2, q3, q4, r, r1, r2, r3, r4)
	λ = _λsq_from_Z11_Z12_Z21(Z11, Z12, Z21)
	c, s, d = _cs_pade3(λ)
	return (; Z11, Z12, Z21, Z22, λ, c, s, d)
end

"""
`Pade4(q, q1, q2, q3, q4, r, r1, r2, r3, r4)` — формулы (65)–(67), (70).
"""
function Pade4(
	q::Complex{T}, q1::Complex{T}, q2::Complex{T}, q3::Complex{T}, q4::Complex{T},
	r::Complex{T}, r1::Complex{T}, r2::Complex{T}, r3::Complex{T}, r4::Complex{T},
) where {T <: AbstractFloat}
	Z11, Z12, Z21, Z22 = _Z_pade(q, q1, q2, q3, q4, r, r1, r2, r3, r4)
	λ = _λsq_from_Z11_Z12_Z21(Z11, Z12, Z21)
	c, s, d = _cs_pade4(λ)
	return (; Z11, Z12, Z21, Z22, λ, c, s, d)
end

"""
`Cayley(q, q1, q2, q3, q4, r, r1, r2, r3, r4)` — формулы (71)–(74).
Используются производные до 4-го порядка включительно (как в (72), (73)).
"""
function Cayley(
	q::Complex{T}, q1::Complex{T}, q2::Complex{T}, q3::Complex{T}, q4::Complex{T},
	r::Complex{T}, r1::Complex{T}, r2::Complex{T}, r3::Complex{T}, r4::Complex{T},
) where {T <: AbstractFloat}
	Z11, Z12, Z21, Z22 = _Z_cayley(q, q1, q2, q3, q4, r, r1, r2, r3, r4)
	λ = _λsq_from_Z11_Z12_Z21(Z11, Z12, Z21)
	c, s, d = _cs_cayley(λ)
	return (; Z11, Z12, Z21, Z22, λ, c, s, d)
end

# ────────────────────────────────────────────────────────────────────────────
# Сборка матрицы Z по формулам (65)–(67) (общая для Pade3 и Pade4).
# ────────────────────────────────────────────────────────────────────────────

function _Z_pade(
	q::Complex{T}, q1::Complex{T}, q2::Complex{T}, q3::Complex{T}, q4::Complex{T},
	r::Complex{T}, r1::Complex{T}, r2::Complex{T}, r3::Complex{T}, r4::Complex{T},
) where {T <: AbstractFloat}
	I_ = im
	# (65): Z₁₁ = a₂ z² − i b z + c₀.
	a2 = (r * q1 - q * r1) / T(180)
	b = one(Complex{T}) - (r * q2 + q * r2) / T(360) + (q1 * r1) / T(60)
	c0 =
		((T(15) - q * r) * (r * q1 - q * r1)) / T(180) +
		(r * q3 - q * r3 + q1 * r2 - r1 * q2) / T(480)
	Z11 = Complex{T}[c0, -I_ * b, a2]

	# (66): Z₁₂ = i·d₃ z³ − d₂ z² + i·d₁ z + d₀.
	d3 = q1 / T(90)
	d2 = q2 / T(180)
	d1 = q1 / T(6) + q3 / T(240) - q * r * q1 / T(90)
	d0 =
		q +
		q * (r * q2 - q * r2) / T(360) +
		(q * r1 - r * q1) * q1 / T(120) +
		q2 / T(24) +
		q4 / T(1920)
	Z12 = Complex{T}[d0, I_ * d1, -d2, I_ * d3]

	# (67): Z₂₁ = −i·e₃ z³ − e₂ z² − i·e₁ z + e₀.
	e3 = r1 / T(90)
	e2 = r2 / T(180)
	e1 = r1 / T(6) + r3 / T(240) - q * r * r1 / T(90)
	e0 =
		r +
		r * (q * r2 - r * q2) / T(360) +
		(r * q1 - q * r1) * r1 / T(120) +
		r2 / T(24) +
		r4 / T(1920)
	Z21 = Complex{T}[e0, -I_ * e1, -e2, -I_ * e3]

	Z22 = poly_neg(Z11)
	return Z11, Z12, Z21, Z22
end

# ────────────────────────────────────────────────────────────────────────────
# Сборка матрицы Z по формулам (71)–(73) (Cayley).
# ────────────────────────────────────────────────────────────────────────────

function _Z_cayley(
	q::Complex{T}, q1::Complex{T}, q2::Complex{T}, q3::Complex{T}, q4::Complex{T},
	r::Complex{T}, r1::Complex{T}, r2::Complex{T}, r3::Complex{T}, r4::Complex{T},
) where {T <: AbstractFloat}
	I_ = im
	# (71): Z₁₁
	a5 = -I_ / T(120)
	a3 = I_ * (q * r - T(5)) / T(60)
	a2 = -(q * r1 - r * q1) / T(80)
	a1 =
		-I_ / T(480) * (
			T(4) * q^2 * r^2 - T(40) * q * r - T(3) * q * r2 + T(8) * q1 * r1 -
			T(3) * r * q2 + T(480)
		)
	a0 =
		(
			T(6) * q^2 * r * r1 - T(6) * q * q1 * r^2 - T(40) * q * r1 - r3 * q +
			T(40) * q1 * r + q1 * r2 - r1 * q2 + q3 * r
		) / T(480)
	Z11 = Complex{T}[a0, a1, a2, a3, zero(Complex{T}), a5]

	# (72): Z₁₂
	b4 = q / T(120)
	b3 = I_ * q1 / T(40)
	b2 = q / T(12) - q2 / T(480) - q^2 * r / T(60)
	b1 = I_ * (q1 / T(6) - q * r * q1 / T(40) + q3 / T(240))
	b0 =
		-q1^2 * r / T(120) + q1 * r1 * q / T(120) - q * r * q2 / T(240) -
		q^2 * r / T(12) + q^3 * r^2 / T(120) + q4 / T(1920) + q2 / T(24) + q -
		q^2 * r2 / T(160)
	Z12 = Complex{T}[b0, b1, b2, b3, b4]

	# (73): Z₂₁
	g4 = r / T(120)
	g3 = -I_ * r1 / T(40)
	g2 = r / T(12) - r2 / T(480) - q * r^2 / T(60)
	g1 = -I_ * (r1 / T(6) - q * r * r1 / T(40) + r3 / T(240))
	g0 =
		-r1^2 * q / T(120) + q1 * r1 * r / T(120) - q * r * r2 / T(240) -
		q * r^2 / T(12) + q^2 * r^3 / T(120) + r4 / T(1920) + r2 / T(24) + r -
		r^2 * q2 / T(160)
	Z21 = Complex{T}[g0, g1, g2, g3, g4]

	Z22 = poly_neg(Z11)
	return Z11, Z12, Z21, Z22
end

# ────────────────────────────────────────────────────────────────────────────
# Padé-пары (69), (70), (74). Возвращают `(c, s, d)` — полиномы от z после
# подстановки λ² → λ(z) (числитель `c_n`, числитель `s_n/λ`, общий знаменатель).
# ────────────────────────────────────────────────────────────────────────────

@inline function _accumulate_powers(λ::Vector{Complex{T}}, n::Int) where {T <: AbstractFloat}
	# Вернёт `[λ⁰, λ¹, λ², …, λⁿ]` как массив полиномов от z. `λ⁰ = 1`.
	pw = Vector{Vector{Complex{T}}}(undef, n + 1)
	pw[1] = Complex{T}[one(Complex{T})]
	@inbounds for k in 1:n
		pw[k + 1] = poly_mul(pw[k], λ)
	end
	return pw
end

@inline function _build_poly(pw::Vector{Vector{Complex{T}}}, coeffs::Vector{T}) where {T <: AbstractFloat}
	# Σ_{k=0}^{n} coeffs[k+1] · pw[k+1]. coeffs — вещественные; результат — Complex{T}.
	out = Complex{T}[]
	@inbounds for k in eachindex(coeffs)
		α = Complex{T}(coeffs[k])
		α == 0 && continue
		term = poly_scale(pw[k], α)
		out = isempty(out) ? term : poly_add(out, term)
	end
	isempty(out) && return Complex{T}[zero(Complex{T})]
	return out
end

function _cs_pade3(λ::Vector{Complex{T}}) where {T <: AbstractFloat}
	# (69): степени до λ⁶.
	pw = _accumulate_powers(λ, 3)  # λ⁰, λ¹, λ², λ³ относительно λ²; здесь сами λ — это λ².
	c_nums = T[T(1), T(9) / T(20), T(11) / T(600), T(1) / T(14400)]
	s_nums = T[T(1), T(7) / T(60), T(1) / T(600), T(0)]
	d_nums = T[T(1), -T(1) / T(20), T(1) / T(600), -T(1) / T(14400)]
	c = _build_poly(pw, c_nums)
	s = _build_poly(pw, s_nums)
	d = _build_poly(pw, d_nums)
	return c, s, d
end

function _cs_pade4(λ::Vector{Complex{T}}) where {T <: AbstractFloat}
	# (70): степени до λ⁸.
	pw = _accumulate_powers(λ, 4)
	c_nums = T[T(1), T(13) / T(28), T(289) / T(11760), T(19) / T(70560), T(1) / T(2822400)]
	s_nums = T[T(1), T(11) / T(84), T(37) / T(11760), T(1) / T(70560), T(0)]
	d_nums = T[T(1), -T(1) / T(28), T(3) / T(3920), -T(1) / T(70560), T(1) / T(2822400)]
	c = _build_poly(pw, c_nums)
	s = _build_poly(pw, s_nums)
	d = _build_poly(pw, d_nums)
	return c, s, d
end

"""
`substitute_z_to_w(p_z, h; D=length(p_z)-1)` — линейно-дробная подстановка
`z = ih·(1−w)/(1+w)` с приведением к общему знаменателю `(1+w)^D`.

Принимает полином `p_z(z) = Σ_k p_z[k+1] z^k` (восходящий порядок коэффициентов)
и шаг `h`. Возвращает кортеж `(numerator, denominator)`:

* `numerator(w)` — полином от `w` степени ровно `D`,
* `denominator(w) = (1+w)^D` — общий знаменатель.

Тогда `p_z(ih·(1−w)/(1+w)) ≡ numerator(w) / denominator(w)`.

Замены `z^k → (ih)^k·(1−w)^k·(1+w)^{D−k} / (1+w)^D` обеспечивают единый
знаменатель `(1+w)^D` для всех слагаемых. Чтобы привести семейство полиномов
(например, элементы матрицы `Z`) к одному общему знаменателю, нужно передать
одинаковое `D` для всех — обычно максимальную степень в семействе.
"""
function substitute_z_to_w(
	p_z::Vector{Complex{T}}, h::T;
	D::Int = length(p_z) - 1,
) where {T <: AbstractFloat}
	deg_p = length(p_z) - 1
	D >= deg_p || throw(ArgumentError("D=$(D) must be ≥ deg(p_z)=$(deg_p)"))

	onepw = Complex{T}[one(Complex{T}), one(Complex{T})]
	omw = Complex{T}[one(Complex{T}), -one(Complex{T})]

	onepw_pow = Vector{Vector{Complex{T}}}(undef, D + 1)
	onepw_pow[1] = Complex{T}[one(Complex{T})]
	@inbounds for k in 1:D
		onepw_pow[k + 1] = poly_mul(onepw_pow[k], onepw)
	end
	omw_pow = Vector{Vector{Complex{T}}}(undef, deg_p + 1)
	omw_pow[1] = Complex{T}[one(Complex{T})]
	@inbounds for k in 1:deg_p
		omw_pow[k + 1] = poly_mul(omw_pow[k], omw)
	end

	num = zeros(Complex{T}, D + 1)
	ihpow = one(Complex{T})  # (ih)^0
	ih = im * Complex{T}(h)
	@inbounds for k in 0:deg_p
		coef = p_z[k + 1] * ihpow
		if !iszero(coef)
			term = poly_mul(omw_pow[k + 1], onepw_pow[D - k + 1])
			for i in eachindex(term)
				num[i] += coef * term[i]
			end
		end
		ihpow *= ih
	end
	return num, onepw_pow[D + 1]
end

function _cs_cayley(λ::Vector{Complex{T}}) where {T <: AbstractFloat}
	# (74): c₁ = (1 + λ²/4)/(1 − λ²/4), s₁/λ = 1/(1 − λ²/4).
	pw = _accumulate_powers(λ, 1)
	c_nums = T[T(1), T(1) / T(4)]
	s_nums = T[T(1), T(0)]
	d_nums = T[T(1), -T(1) / T(4)]
	c = _build_poly(pw, c_nums)
	s = _build_poly(pw, s_nums)
	d = _build_poly(pw, d_nums)
	return c, s, d
end

end # module SchemesZ
