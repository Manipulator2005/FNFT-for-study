module FNFT_Pade4

include(joinpath(@__DIR__, "..", "include", "fft_setup.jl"))
using .FFT_setup: FFTWorkspace

include(joinpath(@__DIR__, "..", "include", "Polynomials.jl"))
using .Polynomials: Polynomial, Polynomial_empty_with_degree

include(joinpath(@__DIR__, "..", "include", "S_matrix.jl"))
using .SMatrix: S_matrix, copy_s_matrix!, matmul!, SMatrixFFTWorkspace, matmul_smart!

include(joinpath(@__DIR__, "..", "include", "Schemes_Z.jl"))
import .SchemesZ

using NFFT: plan_nfft
using FFTW: fft, ifft

export compute_FNFT_Pade4,
       FNFT_Pade4_compute_derivative_storage, FNFT_Pade4_preallocate_memory,
       FNFT_Pade4_initialize_S_matrices!, FNFT_Pade4_compute_S!

mutable struct DerivStorage{T <: AbstractFloat}
	q0::Vector{Complex{T}}
	q1::Vector{Complex{T}}
	q2::Vector{Complex{T}}
	q3::Vector{Complex{T}}
	q4::Vector{Complex{T}}
	r0::Vector{Complex{T}}
	r1::Vector{Complex{T}}
	r2::Vector{Complex{T}}
	r3::Vector{Complex{T}}
	r4::Vector{Complex{T}}
end

@inline function mat_empty(::Type{T}, deg::Int) where {T <: AbstractFloat}
	return S_matrix(
		Polynomial_empty_with_degree(deg, T),
		Polynomial_empty_with_degree(deg, T),
		Polynomial_empty_with_degree(deg, T),
		Polynomial_empty_with_degree(deg, T),
	)
end

@inline function set_poly_from_vec!(p::Polynomial{T}, c::Vector{Complex{T}}) where {T <: AbstractFloat}
	d = length(c) - 1
	if length(p.coeffs) < d + 1
		resize!(p.coeffs, d + 1)
	end
	p.deg = d
	@inbounds for i in 1:(d + 1)
		p.coeffs[i] = c[i]
	end
	return p
end

# Максимальный |c_i| среди всех коэффициентов S-матрицы (по 4 полиномам).
@inline function _max_abs_in_S_matrix(S::S_matrix{T}) where {T <: AbstractFloat}
	m = zero(T)
	@inbounds for p in (S.a11, S.a12, S.a21, S.a22)
		for i in 1:(p.deg + 1)
			a = abs(p.coeffs[i])
			m = a > m ? a : m
		end
	end
	return m
end

# Умножить все коэффициенты 4 полиномов S-матрицы на скаляр α (in place).
@inline function _scale_S_matrix!(S::S_matrix{T}, α::T) where {T <: AbstractFloat}
	@inbounds for p in (S.a11, S.a12, S.a21, S.a22)
		for i in 1:(p.deg + 1)
			p.coeffs[i] *= α
		end
	end
	return S
end

# Деление всего уровня дерева на общий масштаб (max |c_i| по всем матрицам уровня).
# Скаляр одинаков для всех 4 элементов всех S-матриц уровня — поэтому при ρ = b/a
# делитель сокращается; на финальный результат это влияния не оказывает.
@inline function _normalize_level!(level::Vector{S_matrix{T}}) where {T <: AbstractFloat}
	m = zero(T)
	@inbounds for S in level
		mk = _max_abs_in_S_matrix(S)
		m = mk > m ? mk : m
	end
	(m > zero(T) && isfinite(m)) || return level
	α = inv(m)
	@inbounds for S in level
		_scale_S_matrix!(S, α)
	end
	return level
end

@inline function poly_scale(p::Vector{Complex{T}}, α::Complex{T}) where {T <: AbstractFloat}
	out = similar(p)
	@inbounds for i in eachindex(p)
		out[i] = α * p[i]
	end
	return out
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

@inline function poly_sub(a::Vector{Complex{T}}, b::Vector{Complex{T}}) where {T <: AbstractFloat}
	poly_add(a, poly_scale(b, Complex{T}(-1)))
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

function poly_pow(p::Vector{Complex{T}}, n::Int) where {T <: AbstractFloat}
	n == 0 && return Complex{T}[one(Complex{T})]
	r = copy(p)
	for _ in 2:n
		r = poly_mul(r, p)
	end
	return r
end

@inline function poly_w2(c0::Complex{T}, c1::Complex{T}, c2::Complex{T}) where {T <: AbstractFloat}
	Complex{T}[c0, c1, c2]
end

@inline function poly_w3(c0::Complex{T}, c1::Complex{T}, c2::Complex{T}, c3::Complex{T}) where {T <: AbstractFloat}
	Complex{T}[c0, c1, c2, c3]
end

"""
`_midpoints_via_fft(signal, τ)` — спектральная интерполяция значений `q` и
производных `q⁽¹⁾..q⁽⁴⁾` в мидлоты `t_{k+0.5}, k=1..N-1` через FFT-свёртку
(sinc-ядро). Возвращает 5 массивов длины `N-1`.

**Идея.** Для дискретного периодического сигнала `q[k] = q(t_k)` имеется
тригонометрическая интерполяция `q(t) = (1/N) Σ_m Q_m · exp(i·k_m·t)` с
`k_m = 2π·m̂/(N·τ)` (где `m̂ = m` при `m ≤ N/2`, иначе `m̂ = m - N`). Тогда:

* **Значение в мидлоте**: `q(t_k + τ/2) = IFFT[Q_m · exp(i·π·m̂/N)][k]`.
* **Производная порядка `n` в мидлоте**: `q⁽ⁿ⁾(t_k + τ/2) = IFFT[Q_m · (i·k_m)ⁿ · exp(i·π·m̂/N)][k]`.

Стоимость: 1 FFT + 5 IFFT длины `N` → `O(N log N)`. Точность: для гладкого
**квази-периодического** сигнала (с почти-нулевыми хвостами или с равными
граничными значениями) — экспоненциально малая (super-algebraic). Для сигналов
со скачком на периодическом wrap-е (`signal[N] ≠ signal[1]`) — у границ
проявляется Гиббс O(1/k); это, например, Test 3 Ex2.

Заменяет O(τ²)-усреднение `(q[k]+q[k+1])/2`, которое доминировало в полной
ошибке схемы Padé n=4.

Особый случай: для чётных `N` нулим Nyquist-моду (`m = N/2`) во избежание
неоднозначности знака `m̂ = ±N/2` после полу-шага сдвига.
"""
function _midpoints_via_fft(signal::AbstractVector{Complex{T}}, τ::T) where {T <: AbstractFloat}
	N = length(signal)
	M = N - 1
	Q = fft(Vector{Complex{T}}(signal))

	Qm  = Vector{Complex{T}}(undef, N)
	Q1m = similar(Qm); Q2m = similar(Qm); Q3m = similar(Qm); Q4m = similar(Qm)

	twoπ = T(2π)
	piT = T(π)
	@inbounds for j in 1:N
		m = j - 1
		# Centered wavenumber: m̂ = m if m ≤ N/2, else m - N.
		m_signed = m <= N ÷ 2 ? T(m) : T(m - N)
		is_nyquist = (N % 2 == 0) && (m == N ÷ 2)

		# k_m = 2π·m̂/(N·τ); shift = exp(i·π·m̂/N) — полу-шаг сдвига `τ/2 → πm̂/N`.
		k_m = twoπ * m_signed / (T(N) * τ)
		shift = exp(im * piT * m_signed / T(N))
		ikm = im * k_m

		base = Q[j] * shift
		v0 = base
		v1 = base * ikm
		v2 = v1 * ikm
		v3 = v2 * ikm
		v4 = v3 * ikm
		if is_nyquist
			# m̂ = ±N/2 неоднозначен — обнуление сохраняет вещественность результата
			# для вещественных сигналов; для комплексных — устраняет artefact.
			v0 = zero(Complex{T}); v1 = zero(Complex{T}); v2 = zero(Complex{T})
			v3 = zero(Complex{T}); v4 = zero(Complex{T})
		end
		Qm[j]  = v0; Q1m[j] = v1; Q2m[j] = v2; Q3m[j] = v3; Q4m[j] = v4
	end

	qm_full  = ifft(Qm)
	q1m_full = ifft(Q1m)
	q2m_full = ifft(Q2m)
	q3m_full = ifft(Q3m)
	q4m_full = ifft(Q4m)

	# IFFT возвращает значения в `N` точках вида `t_k + τ/2`, k=0..N-1. Нам
	# нужны мидлоты интервалов `k=1..N-1` (между t_k и t_{k+1}); это первые
	# `N-1` отсчётов. Последний отсчёт `t_{N-1} + τ/2` лежит за пределами
	# `[T₁, T₂]` и отбрасывается.
	qm  = qm_full[1:M]
	q1m = q1m_full[1:M]
	q2m = q2m_full[1:M]
	q3m = q3m_full[1:M]
	q4m = q4m_full[1:M]
	return qm, q1m, q2m, q3m, q4m
end

"""
`derivatives_7pt(qm3, qm2, qm1, q0, qp1, qp2, qp3, τ)` — 7-точечный центральный
конечно-разностный стенсил для производных `q', q'', q''', q''''` в **узле
сетки**. Порядки точности: `q'`, `q''` — O(τ⁶), `q'''`, `q''''` — O(τ⁴) (на 2
порядка лучше 5-точечного `derivatives_5pt`). Для O(τ⁶) глобальной сходимости
схемы это даёт запас прочности по производным q⁽³⁾, q⁽⁴⁾.
"""
@inline function derivatives_7pt(qm3, qm2, qm1, q0, qp1, qp2, qp3, τ::T) where {T <: AbstractFloat}
	invτ  = one(T) / τ
	invτ2 = invτ * invτ
	invτ3 = invτ2 * invτ
	invτ4 = invτ2 * invτ2
	# d¹ O(τ⁶): (1/60τ) · [-qm3 + 9qm2 - 45qm1 + 45qp1 - 9qp2 + qp3]
	q1 = (-qm3 + T(9)*qm2 - T(45)*qm1 + T(45)*qp1 - T(9)*qp2 + qp3) * (invτ / T(60))
	# d² O(τ⁶): (1/180τ²) · [2qm3 - 27qm2 + 270qm1 - 490q0 + 270qp1 - 27qp2 + 2qp3]
	q2 = (T(2)*qm3 - T(27)*qm2 + T(270)*qm1 - T(490)*q0 + T(270)*qp1 - T(27)*qp2 + T(2)*qp3) * (invτ2 / T(180))
	# d³ O(τ⁴): (1/8τ³) · [qm3 - 8qm2 + 13qm1 - 13qp1 + 8qp2 - qp3]
	q3 = (qm3 - T(8)*qm2 + T(13)*qm1 - T(13)*qp1 + T(8)*qp2 - qp3) * (invτ3 / T(8))
	# d⁴ O(τ⁴): (1/6τ⁴) · [-qm3 + 12qm2 - 39qm1 + 56q0 - 39qp1 + 12qp2 - qp3]
	q4 = (-qm3 + T(12)*qm2 - T(39)*qm1 + T(56)*q0 - T(39)*qp1 + T(12)*qp2 - qp3) * (invτ4 / T(6))
	return q1, q2, q3, q4
end

"""
`_grid_derivatives_then_avg(signal, τ, κ)` — вычисление `q⁽ⁿ⁾, n=0..4` в **мидлотах
интервалов** `t_{k+0.5}, k=1..N-1` через 5-точечный центральный стенсил
**на узлах сетки** + усреднение `(value[k] + value[k+1])/2` для переноса в мидлот.
Граничные узлы — clamped extension (повторение крайнего значения).

* Точность производных на узле: `q', q''` — O(τ⁶), `q''', q''''` — O(τ⁴) (7-pt стенсил).
* Точность переноса узел→мидлот через усреднение: O(τ²).

Этот fallback **робастен к разрывам сигнала на границе** (Test 3 Ex2): локальный
стенсил не «видит» дальний край интервала и не страдает от Гиббса периодического
расширения, в отличие от `_midpoints_via_fft`.
"""
function _grid_derivatives_then_avg(signal::AbstractVector{Complex{T}}, τ::T, κ::Int) where {T <: AbstractFloat}
	N = length(signal)
	M = N - 1
	@inline r_pair(v) = κ == 1 ? -conj(v) : conj(v)

	# Clamped padding слева/справа (по 3 точки) для применения 7-pt stencil на границах.
	qp = Vector{Complex{T}}(undef, N + 6)
	qp[4:end-3] .= signal
	qp[1] = signal[1]; qp[2] = signal[1]; qp[3] = signal[1]
	qp[end-2] = signal[end]; qp[end-1] = signal[end]; qp[end] = signal[end]

	q0_n = Vector{Complex{T}}(undef, N); q1_n = similar(q0_n); q2_n = similar(q0_n); q3_n = similar(q0_n); q4_n = similar(q0_n)
	r0_n = similar(q0_n); r1_n = similar(q0_n); r2_n = similar(q0_n); r3_n = similar(q0_n); r4_n = similar(q0_n)
	# Convention: q^(k) = τ^(k+1)·∂_t^k q (см. _midpoints_via_fft variant).
	τ2 = τ * τ; τ3 = τ2 * τ; τ4 = τ3 * τ; τ5 = τ4 * τ
	for k in 1:N
		idx = k + 3
		qm3, qm2, qm1 = qp[idx-3], qp[idx-2], qp[idx-1]
		qc            = qp[idx]
		qp1v, qp2, qp3 = qp[idx+1], qp[idx+2], qp[idx+3]
		rm3, rm2, rm1 = r_pair(qm3), r_pair(qm2), r_pair(qm1)
		rc            = r_pair(qc)
		rp1, rp2, rp3 = r_pair(qp1v), r_pair(qp2), r_pair(qp3)
		qd1, qd2, qd3, qd4 = derivatives_7pt(qm3, qm2, qm1, qc, qp1v, qp2, qp3, τ)
		rd1, rd2, rd3, rd4 = derivatives_7pt(rm3, rm2, rm1, rc, rp1, rp2, rp3, τ)
		q0_n[k] = τ * qc;  q1_n[k] = τ2 * qd1; q2_n[k] = τ3 * qd2; q3_n[k] = τ4 * qd3; q4_n[k] = τ5 * qd4
		r0_n[k] = τ * rc;  r1_n[k] = τ2 * rd1; r2_n[k] = τ3 * rd2; r3_n[k] = τ4 * rd3; r4_n[k] = τ5 * rd4
	end
	# Линейное усреднение узел→мидлот (O(τ²)): робастно к boundary-jump (Ex2),
	# где Lagrange-интерполяции более высокого порядка дают артефакты.
	q0 = Vector{Complex{T}}(undef, M); q1 = similar(q0); q2 = similar(q0); q3 = similar(q0); q4 = similar(q0)
	r0 = similar(q0); r1 = similar(q0); r2 = similar(q0); r3 = similar(q0); r4 = similar(q0)
	half = T(1) / T(2)
	@inbounds for k in 1:M
		q0[k] = (q0_n[k] + q0_n[k+1]) * half; q1[k] = (q1_n[k] + q1_n[k+1]) * half
		q2[k] = (q2_n[k] + q2_n[k+1]) * half; q3[k] = (q3_n[k] + q3_n[k+1]) * half
		q4[k] = (q4_n[k] + q4_n[k+1]) * half
		r0[k] = (r0_n[k] + r0_n[k+1]) * half; r1[k] = (r1_n[k] + r1_n[k+1]) * half
		r2[k] = (r2_n[k] + r2_n[k+1]) * half; r3[k] = (r3_n[k] + r3_n[k+1]) * half
		r4[k] = (r4_n[k] + r4_n[k+1]) * half
	end
	return DerivStorage(q0, q1, q2, q3, q4, r0, r1, r2, r3, r4)
end

"""
`FNFT_Pade4_compute_derivative_storage(signal, τ, κ; midpoint_method=:auto)` —
вычисляет значения `q⁽ⁿ⁾, n=0..4` **в мидлотах интервалов** длины `N-1`.

* `:fft` — спектральная интерполяция через FFT-свёртку (`_midpoints_via_fft`).
  Super-algebraic для гладких сигналов с почти-периодическим расширением,
  но генерирует Гиббс O(1) при `signal[N] ≠ signal[1]`.
* `:grid_avg` — 5-pt стенсил на узлах + усреднение в мидлот (O(τ²) перенос).
  Робастен к разрывам на границе.
* `:auto` (default) — выбор по эвристике: `:fft`, если относительный скачок
  на границе `|signal[N] − signal[1]| / max|signal|` мал (`< 1e-3`), иначе `:grid_avg`.
"""
function FNFT_Pade4_compute_derivative_storage(signal::AbstractVector{Complex{T}}, τ::T, κ::Int;
		midpoint_method::Symbol = :auto) where {T <: AbstractFloat}
	if midpoint_method == :auto
		mx = maximum(abs, signal)
		jump = abs(signal[end] - signal[1])
		# Threshold 1e-3: при разрыве `jump/max > 1e-3` Гиббс FFT-интерполяции
		# доминирует над per-interval точностью Pade-схемы; используем fallback
		# на сеточный стенсил, который локален и не страдает от Гиббса.
		midpoint_method = (mx > 0 && jump / mx < T(1e-3)) ? :fft : :grid_avg
	end

	if midpoint_method === :grid_avg
		return _grid_derivatives_then_avg(signal, τ, κ)
	end

	# FFT-midpoint: спектральная интерполяция через FFT-свёртку (super-algebraic
	# для гладких квази-периодических сигналов).
	N = length(signal)
	M = N - 1
	@inline r_pair(v) = κ == 1 ? -conj(v) : conj(v)
	r_signal = Complex{T}[r_pair(s) for s in signal]

	qm, q1m, q2m, q3m, q4m = _midpoints_via_fft(signal, τ)
	rm, r1m, r2m, r3m, r4m = _midpoints_via_fft(r_signal, τ)

	q0 = similar(qm); q1 = similar(qm); q2 = similar(qm); q3 = similar(qm); q4 = similar(qm)
	r0 = similar(qm); r1 = similar(qm); r2 = similar(qm); r3 = similar(qm); r4 = similar(qm)
	# Convention из статьи (Medvedev 2020): после подстановки s=(t-t_0)/τ величина
	# `q̃(s) = τ·q(τs+t_0)` дифференцируется по s. Тогда `q̃^(k)(s) = τ^(k+1)·∂_t^k q`.
	# Это и есть "q^(k)" в формулах (65)-(67) — все коэффициенты безразмерны.
	τ2 = τ * τ; τ3 = τ2 * τ; τ4 = τ3 * τ; τ5 = τ4 * τ
	@inbounds for k in 1:M
		q0[k] = τ  * qm[k]
		q1[k] = τ2 * q1m[k]; q2[k] = τ3 * q2m[k]; q3[k] = τ4 * q3m[k]; q4[k] = τ5 * q4m[k]
		r0[k] = τ  * rm[k]
		r1[k] = τ2 * r1m[k]; r2[k] = τ3 * r2m[k]; r3[k] = τ4 * r3m[k]; r4[k] = τ5 * r4m[k]
	end
	return DerivStorage(q0, q1, q2, q3, q4, r0, r1, r2, r3, r4)
end

function FNFT_Pade4_preallocate_memory(M::Int, T::Type{<:AbstractFloat})
	numbers_of_matrices_at_lvl = Int[]
	n = M
	while n > 1
		push!(numbers_of_matrices_at_lvl, n)
		n = (n + 1) ÷ 2
	end
	push!(numbers_of_matrices_at_lvl, 1)
	levels = length(numbers_of_matrices_at_lvl)
	# Pade4 leaf maxdeg = 24. Складывается так: `s_nums = [1, 11/84, 37/11760, 1/70560, 0]`
	# в `_cs_pade4` имеет последний нулевой коэффициент (скипается в `_build_poly`),
	# поэтому `deg(s) = 3·6 = 18` (не 4·6=24, как было бы при ненулевом старшем коэф.).
	# Тогда `s·Z₁₂` имеет `deg = 18+3 = 21`, `c + s·Z₁₁` имеет `max(24, 18+2) = 24`,
	# `sc.d` степени 24. Итог: `D = max(25, 22, 22, 25, 25) - 1 = 24`.
	maxdeg = 24
	mat_buffer = Vector{Vector{S_matrix{T}}}(undef, levels)
	for i in 1:levels
		nlvl = numbers_of_matrices_at_lvl[i]
		mat_buffer[i] = [mat_empty(T, 2^(i-1) * maxdeg) for _ in 1:nlvl]
	end
	tmp_cap = maxdeg * 2^(levels - 1)
	tmp_mat = mat_empty(T, tmp_cap)
	return mat_buffer, numbers_of_matrices_at_lvl, tmp_mat
end

"""
Заполнение листового уровня дерева S-матриц **по выбранной схеме** (Padé n=4):

1. На каждом интервале `k` строятся полиномы от `z` через `SchemesZ.Pade4`:
   `Z₁₁(z), Z₁₂(z), Z₂₁(z) = −Z₁₁(z), c(z), s(z), d(z)` — формулы (65)–(67), (70).
2. Числители `T̂(z) = c(z)·σ₀ + s(z)·Z(z)` собираются как четыре полинома от z
   (без деления на `d(z)`).
3. Подстановкой `z = ih·(1−w)/(1+w)` (см. `SchemesZ.substitute_z_to_w`) каждый
   из них переводится в полином от `w` степени `D = max_ij deg_z T̂_ij` с
   общим знаменателем `(1+w)^D`. **Хранятся только числители** — общий
   знаменатель `(1+w)^D · d(z(w))` одинаков для всех элементов матрицы и
   для всех листьев, поэтому полностью сокращается в `ρ = b/a`.
"""
function FNFT_Pade4_initialize_S_matrices!(
	ds::DerivStorage{T},
	mat_buffer::Vector{Vector{S_matrix{T}}},
	h::T,
) where {T <: AbstractFloat}
	# `ds.q*[k]` хранит значения и производные **в мидлоте** k-го интервала
	# `t_{k+0.5}` (см. `FNFT_Pade4_compute_derivative_storage`). `length = N - 1`,
	# что совпадает с числом листьев `M = N - 1`.
	M = length(mat_buffer[1])
	@assert M <= length(ds.q0) "mat_buffer[1] больше, чем DerivStorage"
	for k in 1:M
		q,  q1, q2, q3, q4 = ds.q0[k], ds.q1[k], ds.q2[k], ds.q3[k], ds.q4[k]
		r,  r1, r2, r3, r4 = ds.r0[k], ds.r1[k], ds.r2[k], ds.r3[k], ds.r4[k]
		# Полиномы Z, c, s, d от z по формулам Pade4 (65)–(67), (70).
		sc = SchemesZ.Pade4(q, q1, q2, q3, q4, r, r1, r2, r3, r4)
		# T̂(z) = c·σ₀ + s·Z — числители (общий знаменатель `d(z)` хранится отдельно).
		sZ11 = poly_mul(sc.s, sc.Z11)
		T11_z = poly_add(sc.c, sZ11)
		T12_z = poly_mul(sc.s, sc.Z12)
		T21_z = poly_mul(sc.s, sc.Z21)
		T22_z = poly_sub(sc.c, sZ11)  # Z₂₂ = −Z₁₁
		# Общий w-знаменатель — `(1+w)^D` для всей матрицы T̂.
		D = max(length(T11_z), length(T12_z), length(T21_z), length(T22_z), length(sc.d)) - 1
		# Подстановка z → w (без сохранения w-знаменателя — он одинаков и сокращается).
		N11, _ = SchemesZ.substitute_z_to_w(T11_z, h; D = D)
		N12, _ = SchemesZ.substitute_z_to_w(T12_z, h; D = D)
		N21, _ = SchemesZ.substitute_z_to_w(T21_z, h; D = D)
		N22, _ = SchemesZ.substitute_z_to_w(T22_z, h; D = D)
		set_poly_from_vec!(mat_buffer[1][k].a11, N11)
		set_poly_from_vec!(mat_buffer[1][k].a12, N12)
		set_poly_from_vec!(mat_buffer[1][k].a21, N21)
		set_poly_from_vec!(mat_buffer[1][k].a22, N22)
	end
	# **Per-leaf нормировка**: каждый лист делится на свой `max|c|`.
	# При |q| ≪ 1 на границе сигнала (например, Ex3: |q|≈10⁻¹⁴) нерманализованные
	# граничные листья имеют |коэф|≈10⁻¹⁴; при композиции дерева такие листья
	# умножаются друг с другом, и накопленная кратность ≈ 10⁻¹⁴⁰⁺ убирает все
	# значащие разряды результата (и ниже underflow в денормали → ρ ≡ 0). Per-leaf
	# норма поднимает каждую матрицу к |max|=1, общий скаляр сокращается в `ρ = b/a`.
	@inbounds for k in 1:M
		mk = _max_abs_in_S_matrix(mat_buffer[1][k])
		(mk > zero(T) && isfinite(mk)) && _scale_S_matrix!(mat_buffer[1][k], inv(mk))
	end
	return nothing
end

function FNFT_Pade4_compute_S!(
	mat_buffer::Vector{Vector{S_matrix{T}}},
	numbers_of_matrices_at_lvl::Vector{Int},
	tmp_mat::S_matrix{T},
) where {T <: AbstractFloat}
	ws  = FFTWorkspace(T, 1)
	sws = SMatrixFFTWorkspace(T, 1)
	for lvl in 2:length(numbers_of_matrices_at_lvl)
		curr_n = numbers_of_matrices_at_lvl[lvl]
		prev_n = numbers_of_matrices_at_lvl[lvl - 1]
		for k in 1:curr_n
			left = 2 * k - 1
			right = left + 1
			if right <= prev_n
				A = mat_buffer[lvl - 1][right]
				B = mat_buffer[lvl - 1][left]
				C = mat_buffer[lvl][k]
				matmul_smart!(C, A, B, tmp_mat, ws, sws)
			else
				copy_s_matrix!(mat_buffer[lvl][k], mat_buffer[lvl - 1][left])
			end
		end
		# После уровня — нормировка одной константой по всем матрицам уровня.
		_normalize_level!(mat_buffer[lvl])
	end
	return nothing
end

"""
`_eval_root_at_w_grid(coefs, ζ_vals, h, τ; m=12)` — оценка полинома `P(w) = Σ aₖ wᵏ`
на сетке `wₖ = exp(2i·atan(τ·ζₖ/h))` через NFFT (Keiner-Kunis-Potts). Точечная сложность
`O(D log D + N log(1/ε))`, общая `O(N log² N)`.

Конформное отображение `z(w) = ih(1−w)/(1+w)` с `z = τζ` (статья Medvedev 2020,
eq. (60)) даёт `w = exp(2i·atan(τ·ζ/h))` на единичной окружности.

Почему **не CZT (Bluestein)**. Bluestein-CZT использует chirp-таблицу `c^(n²/2)`,
которая в Float64 хранится с погрешностью `|n²·θ_c|·ε`. При `n ~ deg/2 ~ 12000`,
`θ_c ~ 10⁻³` это даёт фазовую ошибку `~3·10⁻¹¹`, ломающую все значащие разряды
после oversample-FFT. NFFT работает через kernel-based interpolation на oversampled
сетке (без `n²·θ`-усиления), и сохраняет точность `~ deg·log(N)·ε`, ограниченную
самим qualification коэффициентов после FFT-композиции.
"""
function _eval_root_at_w_grid(coefs::Vector{Complex{T}}, ζ_vals::AbstractVector{<:Number}, h::T, τ::T;
                              m::Int = 12) where {T <: AbstractFloat}
	xs = T[T(2) * atan(τ * real(ζ) / h) / T(2π) for ζ in ζ_vals]
	Lc = length(coefs)
	halfL = Lc ÷ 2
	plan = plan_nfft(-xs, (Lc,); m = m)
	raw = plan * coefs
	twoπ = T(2π)
	return Complex{T}[exp(im * twoπ * xs[j] * halfL) * raw[j] for j in eachindex(xs)]
end

"""
`compute_FNFT_Pade4(signal, T₁, T₂, ζ₁, ζ₂, Δζ, κ; h=15, nfft_m=12)` — fast `O(N log²N)`
вычисление коэффициента отражения `ρ(ζ)` на сетке `ζ_k = ζ₁ + k·Δζ`, k=0..N−1.

Композиция матричного дерева Padé n=4 через FFT-свёртки полиномов от `w`
(см. `FNFT_Pade4_compute_S!`) и одновременная оценка значений корня в `N` точках
через NFFT (`Keiner-Kunis-Potts`).

Каждый лист хранит **четыре числителя** T-матрицы после подстановки `z = ih(1−w)/(1+w)`.
Общий знаменатель `(1+w)^D · d_k(w)` одинаков для всех элементов матрицы и
сокращается в `ρ = b/a`, поэтому не сохраняется.

**Параметр `h`.** Параметр конформного отображения `z(w) = ih(1−w)/(1+w)` (eq. 60),
где `z = τζ` — безразмерная спектральная переменная. Статья (Medvedev et al., 2020)
рекомендует `h ≈ 15` для Padé n=4 (критический максимум `h ≈ 15.57`).
Больший `h` даёт меньший |z| но более узкую дугу w-окружности при оценке.

**Параметр `nfft_m`.** Kernel bandwidth для NFFT. По умолчанию `m=12` достаточно для
почти-машинной точности оценки полинома; увеличение даёт незначительное улучшение,
т.к. узкое место — не оценка, а точность самих коэффициентов корня после FFT-дерева.

**Численное замечание.** Точность fast-варианта в double precision ограничена
`~deg·log(N)·ε`-ошибкой коэффициентов корня. При умеренных `N \\lesssim 512` это
даёт rel L2 `\\sim 10⁻²` (сравнимо с pointwise `O(N²)`); при больших `N` ошибка
растёт линейно. Для машинной точности на больших `N` нужно поднять разрядность
всего пайплайна (DoubleFloats / Float128) или перейти на схемы с `degree(T_k)=2`.
"""
function compute_FNFT_Pade4(signal::AbstractVector{Complex{T}}, T₁::T, T₂::T, ζ₁::Complex{T},
								  ζ₂::Complex{T}, Δζ::Complex{T}, κ::Integer;
								  h::T = T(15), nfft_m::Int = 12,
								  midpoint_method::Symbol = :auto) where {T <: AbstractFloat}
	M = length(signal)
	M >= 2 || throw(ArgumentError("signal must have length ≥ 2"))
	τ = (T₂ - T₁) / (M - 1)
	steps = M - 1
	κ_int = Int(κ)
	ds = FNFT_Pade4_compute_derivative_storage(signal, τ, κ_int; midpoint_method = midpoint_method)
	mat_buffer, lvls, tmp_mat = FNFT_Pade4_preallocate_memory(steps, T)
	# Листья: числители T̂_k(w); общий знаменатель `(1+w)^D · d_k(w)` сокращается в ρ.
	# `h` передаётся как есть (безразмерный параметр substitution `z(w) = ih(1−w)/(1+w)`,
	# где `z = τζ`). Это согласуется с статьёй (Medvedev 2020), eq. (60).
	FNFT_Pade4_initialize_S_matrices!(ds, mat_buffer, h)
	# Глобальная нормировка лиственного уровня (одна константа на все 4 полинома всех листьев).
	_normalize_level!(mat_buffer[1])
	# Композиция дерева через FFT-свёртки (O(N log²N)) с нормировкой каждого уровня.
	FNFT_Pade4_compute_S!(mat_buffer, lvls, tmp_mat)
	S = mat_buffer[end][1]

	ζ_vals = real(ζ₁) .+ (0:(M - 1)) .* real(Δζ)
	a_coefs = S.a11.coeffs[1:(S.a11.deg + 1)]
	b_coefs = S.a21.coeffs[1:(S.a21.deg + 1)]
	a = _eval_root_at_w_grid(a_coefs, ζ_vals, h, τ; m = nfft_m)
	b = _eval_root_at_w_grid(b_coefs, ζ_vals, h, τ; m = nfft_m)

	phase_a = exp(im * ζ₁ * (T₂ - T₁))
	phase_b = exp(im * ζ₁ * (-T₂ - T₁))
	phase_a_step = exp(im * Δζ * (T₂ - T₁))
	phase_b_step = exp(im * Δζ * (-T₂ - T₁))
	@inbounds for k in 1:M
		a[k] *= phase_a
		b[k] *= phase_b
		phase_a *= phase_a_step
		phase_b *= phase_b_step
	end

	ρ = similar(b)
	τ2 = eps(T)
	@inbounds for k in eachindex(a)
		den = abs2(a[k]) + τ2
		ρ[k] = b[k] * conj(a[k]) / den
	end

	# κ=-1 convention transform (как в `FNFT_AL.compute_FNFT_AL`):
	# `ρ[i] ← −conj(ρ[N−i+1])`. Это согласует определение `r = +conj(q)` (defocusing
	# NLS) с противоположным знаком в формуле `ρ_an`. Без этой правки Pade-схема
	# при `κ=-1` даёт `|ρ|≈1` саморasturated значения (см. диагностический тест Ex3).
	if κ == -1
		_apply_kappa_minus_one_convention!(ρ)
	end
	return ρ
end

@inline function _apply_kappa_minus_one_convention!(ρ::AbstractVector{Complex{T}}) where {T <: AbstractFloat}
	N = length(ρ)
	@inbounds for i in 1:(N ÷ 2)
		j = N - i + 1
		li = -conj(ρ[j])
		rj = -conj(ρ[i])
		ρ[i] = li
		ρ[j] = rj
	end
	if isodd(N)
		mid = (N + 1) ÷ 2
		ρ[mid] = -conj(ρ[mid])
	end
	return ρ
end

end # module FNFT_Pade4
