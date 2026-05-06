"""
Шестой порядок для системы Zakharov–Shabat в постановке Medvedev et al. (arXiv:2011.11380, §3.2–3.3).

Обозначения как в статье (после снятия черт): **`q`, `r`** — *безразмерные* `τ·q(t)`, `τ·r(t)` в центре ячейки;
**`z = τ·ζ`** — безразмерный спектральный параметр; производные `q^(n)` — по *времени* `t` от **безразмерных** полей
(т.е. `d/dt (τ q)` = `τ q'`, …).

Матрица шага **`T`**: `ψ_{n+1} = T ψ_n` в виде `T = c_n(λ) I + (s_n(λ)/λ) Z` с `λ² = Z11² + Z12·Z21`.
"""
module ZS_sixth_order

using LinearAlgebra

export zs_transition_matrix,
	zs_compute_derivatives_stencil,
	build_Z_exponential_scheme,
	build_Z_cayley_scheme,
	lambda_squared_Z,
	transition_from_Z

# --- диагональные Padé E_n для exp: коэффициенты c_n(λ), s_n(λ)/λ как рациональные функции от u = λ² (§3.2 (69)–(70)) ---

function _c_s_pade3(u::Complex{T}) where {T <: AbstractFloat}
	d = one(T) - u / T(20) + u^2 / T(600) - u^3 / T(14400)
	numc = one(T) + T(9) / 20 * u + T(11) / T(600) * u^2 + T(1) / T(14400) * u^3
	nums = one(T) + T(7) / T(60) * u + T(1) / T(600) * u^2
	return numc / d, nums / d
end

function _c_s_pade4(u::Complex{T}) where {T <: AbstractFloat}
	d =
		one(T) - u / T(28) + T(3) / T(3920) * u^2 - u^3 / T(70560) + u^4 / T(2822400)
	numc =
		one(T) + T(13) / T(28) * u +
		T(289) / T(11760) * u^2 + T(19) / T(70560) * u^3 + T(1) / T(2822400) * u^4
	nums =
		one(T) + T(11) / T(84) * u + T(37) / T(11760) * u^2 + T(1) / T(70560) * u^3
	return numc / d, nums / d
end

function _c_s_cayley1(u::Complex{T}) where {T <: AbstractFloat}
	d = one(Complex{T}) - u / 4
	return (one(Complex{T}) + u / 4) / d, one(Complex{T}) / d
end

"""λ² ≡ Z₁₁² + Z₁₂ Z₂₁ (соб. число для следовой 2×2)."""
@inline function lambda_squared_Z(Z::AbstractMatrix{Complex{T}}) where {T <: AbstractFloat}
	Z[1, 1]^2 + Z[1, 2] * Z[2, 1]
end

"""
Собрать `Z` по формулам (65)–(67): экспоненциальная схема 6-го порядка (Magnus + диаг. Padé E₃ по `exp`).
`z` — безразмерный `τ·ζ`. Производные — как в статье для безразмерных `τ q`, `τ r`.
"""
function build_Z_exponential_scheme(
	z::Complex{T},
	q::Complex{T}, r::Complex{T},
	q1::Complex{T}, q2::Complex{T}, q3::Complex{T}, q4::Complex{T},
	r1::Complex{T}, r2::Complex{T}, r3::Complex{T}, r4::Complex{T},
) where {T <: AbstractFloat}
	z2 = z * z
	z3 = z2 * z
	d1 = r * q1 - q * r1
	d2 = r * q2 + q * r2
	d3 = r * q3 - q * r3
	jk = q1 * r2 - r1 * q2
	Z11 =
		T(1 // 180) * d1 * z2 -
		im * (one(Complex{T}) - d2 / T(360) + q1 * r1 / T(60)) * z +
		T(1 // 180) * (T(15) - q * r) * d1 +
		T(1 // 480) * (d3 + jk)
	Z12 =
		im * q1 / T(90) * z3 -
		q2 / T(180) * z2 +
		im * (q1 / T(6) + q3 / T(240) - q * r * q1 / T(90)) * z +
		q +
		q * (r * q2 - q * r2) / T(360) +
		(q * r1 - r * q1) * q1 / T(120) +
		q2 / T(24) +
		q4 / T(1920)
	Z21 =
		-im * r1 / T(90) * z3 -
		r2 / T(180) * z2 -
		im * (r1 / T(6) + r3 / T(240) - q * r * r1 / T(90)) * z +
		r +
		r * (q * r2 - r * q2) / T(360) +
		(r * q1 - q * r1) * r1 / T(120) +
		r2 / T(24) +
		r4 / T(1920)
	return Matrix{Complex{T}}([Z11 Z12; Z21 -Z11])
end

"""Формулы (71)–(73): канонический Cayley 6-го порядка."""
function build_Z_cayley_scheme(
	z::Complex{T},
	q::Complex{T}, r::Complex{T},
	q1::Complex{T}, q2::Complex{T}, q3::Complex{T}, q4::Complex{T},
	r1::Complex{T}, r2::Complex{T}, r3::Complex{T}, r4::Complex{T},
) where {T <: AbstractFloat}
	z2 = z * z
	z3 = z2 * z
	z4 = z * z3
	z5 = z * z4
	d1 = q * r1 - r * q1
	sum_qr4 =
		T(4) * q^2 * r^2 - T(40) * q * r - T(3) * q * r2 + T(8) * q1 * r1 -
		T(3) * r * q2 + T(480)
	poly_end =
		T(6) * q^2 * r * r1 - T(6) * q * q1 * r^2 - T(40) * q * r1 - r3 * q + T(40) * q1 * r +
		q1 * r2 -
		r1 * q2 + q3 * r
	Z11 =
		-im / T(120) * z5 +
		im / T(60) * (q * r - T(5)) * z3 -
		d1 / T(80) * z2 -
		im / T(480) * sum_qr4 * z + poly_end / T(480)
	Z12 =
		q / T(120) * z4 +
		im / T(40) * q1 * z3 +
		(q / T(12) - q2 / T(480) - q^2 * r / T(60)) * z2 +
		im * (q1 / T(6) - q * r * q1 / T(40) + q3 / T(240)) * z -
		q1^2 * r / T(120) +
		q1 * r1 * q / T(120) - q * r * q2 / T(240) - q^2 * r / T(12) + q^3 * r^2 / T(120) +
		q4 / T(1920) +
		q2 / T(24) + q - q^2 * r2 / T(160)
	Z21 =
		r / T(120) * z4 -
		im / T(40) * r1 * z3 +
		(r / T(12) - r2 / T(480) - q * r^2 / T(60)) * z2 -
		im * (r1 / T(6) - q * r * r1 / T(40) + r3 / T(240)) * z -
		r1^2 * q / T(120) +
		q1 * r1 * r / T(120) - q * r * r2 / T(240) - r^2 * q / T(12) + r^3 * q^2 / T(120) +
		r4 / T(1920) +
		r2 / T(24) + r - r^2 * q2 / T(160)
	return Matrix{Complex{T}}([Z11 Z12; Z21 -Z11])
end

"""`T = c(λ)I + (s/λ) Z` для следовой `Z`; `u = λ²`."""
function transition_from_Z(
	Z::Matrix{Complex{T}},
	c::Complex{T}, s_over_λ::Complex{T},
) where {T <: AbstractFloat}
	return c * I + s_over_λ * Z
end

"""
Производные по 5-точечному шаблону: для `q1`,`q2` — формулы (15)–(16), для `q3`,`q4` — (12) и (11).
Вход: **физические** отсчёты `q(t_k)` на сетке с шагом `τ`; возвращаются производные **безразмерных** `τ q(t)`.
"""
function zs_compute_derivatives_stencil(
	qm2::Complex{T}, qm1::Complex{T}, q0::Complex{T}, qp1::Complex{T}, qp2::Complex{T},
	τ::T,
) where {T <: AbstractFloat}
	Qm2 = τ * qm2
	Qm1 = τ * qm1
	Q0 = τ * q0
	Qp1 = τ * qp1
	Qp2 = τ * qp2
	invτ = one(T) / τ
	invτ2 = invτ * invτ
	q1 = (-Qp2 + T(8) * Qp1 - T(8) * Qm1 + Qm2) * (invτ / T(12))
	q2 = (-Qp2 + T(16) * Qp1 - T(30) * Q0 + T(16) * Qm1 - Qm2) * (invτ2 / T(12))
	q3 = (Qp2 - T(2) * Qp1 + T(2) * Qm1 - Qm2) * (invτ * invτ2 / T(2))
	q4 = (Qp2 - T(4) * Qp1 + T(6) * Q0 - T(4) * Qm1 + Qm2) * (invτ2^2)
	return q0 * τ, q1, q2, q3, q4
end

"""
Полная матрица перехода `T` для одного шага.

# Аргументы
- `scheme`: `:exp_pade3` (по умолчанию), `:exp_pade4`, `:cayley` — схемы §3.2–3.3.

Остальное: пять последовательных отсчётов поля и шаг `τ`, спектральный параметр `ζ`.
"""
function zs_transition_matrix(
	ζ::Complex{T},
	τ::T,
	qm2::Complex{T}, qm1::Complex{T}, q0::Complex{T}, qp1::Complex{T}, qp2::Complex{T},
	rm2::Complex{T}, rm1::Complex{T}, r0::Complex{T}, rp1::Complex{T}, rp2::Complex{T};
	scheme::Symbol = :exp_pade3,
) where {T <: AbstractFloat}
	q, q1, q2, q3, q4 = zs_compute_derivatives_stencil(qm2, qm1, q0, qp1, qp2, τ)
	r, r1, r2, r3, r4 = zs_compute_derivatives_stencil(rm2, rm1, r0, rp1, rp2, τ)
	z = τ * ζ
	Z =
		scheme == :cayley ? build_Z_cayley_scheme(z, q, r, q1, q2, q3, q4, r1, r2, r3, r4) :
		build_Z_exponential_scheme(z, q, r, q1, q2, q3, q4, r1, r2, r3, r4)
	u = lambda_squared_Z(Z)
	c, sλ =
		scheme == :cayley ? _c_s_cayley1(u) :
		scheme == :exp_pade4 ? _c_s_pade4(u) :
		_c_s_pade3(u)
	return transition_from_Z(Z, c, sλ)
end

end # module
