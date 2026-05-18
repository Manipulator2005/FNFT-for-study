"""
Модуль `FNFT_Pade3` — fast `O(N log²N)` нелинейное преобразование Фурье на основе
**Padé n=3** аппроксимации экспоненты для системы Захарова-Шабата.

Отличия от `FNFT_Pade4`:

* Используется **Padé-пара степени 3** (формула (69) в Medvedev et al.) вместо степени 4 (70).
* Z-матрица та же `_Z_pade` (формулы (65)–(67)), что в Padé n=4 — обе схемы суть
  6-го порядка экспоненциальные с одинаковыми безразмерными производными.
* Степень полинома листа после подстановки `z → w` равна **D=21** (против 27 у Padé n=4).
* Меньший `D` означает лучшее обусловленность в Float64 (динамический диапазон коэф.
  `(ihτ)^k` в `21` раз меньше) и более быстрое FFT-дерево; ценой — теоретический порядок
  сходимости `O(τ⁴)` вместо `O(τ⁶)`.

Использование идентично `FNFT_Pade4` (см. `compute_FNFT_Pade3`).
"""
module FNFT_Pade3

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

export compute_FNFT_Pade3,
       FNFT_Pade3_compute_derivative_storage, FNFT_Pade3_preallocate_memory,
       FNFT_Pade3_initialize_S_matrices!, FNFT_Pade3_compute_S!,
       FNFT_Pade3_compute_S_rolling!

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

@inline function _scale_S_matrix!(S::S_matrix{T}, α::T) where {T <: AbstractFloat}
	@inbounds for p in (S.a11, S.a12, S.a21, S.a22)
		for i in 1:(p.deg + 1)
			p.coeffs[i] *= α
		end
	end
	return S
end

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

"""
`_midpoints_via_fft(signal, τ)` — спектральная интерполяция значений `q` и
производных `q⁽¹⁾..q⁽⁴⁾` в мидлоты `t_{k+0.5}, k=1..N-1` через FFT-свёртку
(sinc-ядро). Возвращает 5 массивов длины `N-1`.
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
		m_signed = m <= N ÷ 2 ? T(m) : T(m - N)
		is_nyquist = (N % 2 == 0) && (m == N ÷ 2)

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

	qm  = qm_full[1:M]
	q1m = q1m_full[1:M]
	q2m = q2m_full[1:M]
	q3m = q3m_full[1:M]
	q4m = q4m_full[1:M]
	return qm, q1m, q2m, q3m, q4m
end

@inline function derivatives_7pt(qm3, qm2, qm1, q0, qp1, qp2, qp3, τ::T) where {T <: AbstractFloat}
	invτ  = one(T) / τ
	invτ2 = invτ * invτ
	invτ3 = invτ2 * invτ
	invτ4 = invτ2 * invτ2
	q1 = (-qm3 + T(9)*qm2 - T(45)*qm1 + T(45)*qp1 - T(9)*qp2 + qp3) * (invτ / T(60))
	q2 = (T(2)*qm3 - T(27)*qm2 + T(270)*qm1 - T(490)*q0 + T(270)*qp1 - T(27)*qp2 + T(2)*qp3) * (invτ2 / T(180))
	q3 = (qm3 - T(8)*qm2 + T(13)*qm1 - T(13)*qp1 + T(8)*qp2 - qp3) * (invτ3 / T(8))
	q4 = (-qm3 + T(12)*qm2 - T(39)*qm1 + T(56)*q0 - T(39)*qp1 + T(12)*qp2 - qp3) * (invτ4 / T(6))
	return q1, q2, q3, q4
end

function _grid_derivatives_then_avg(signal::AbstractVector{Complex{T}}, τ::T, κ::Int) where {T <: AbstractFloat}
	N = length(signal)
	M = N - 1
	@inline r_pair(v) = κ == 1 ? -conj(v) : conj(v)

	# Clamped padding слева/справа (по 3 точки) для применения 7-pt stencil.
	qp = Vector{Complex{T}}(undef, N + 6)
	qp[4:end-3] .= signal
	qp[1] = signal[1]; qp[2] = signal[1]; qp[3] = signal[1]
	qp[end-2] = signal[end]; qp[end-1] = signal[end]; qp[end] = signal[end]

	q0_n = Vector{Complex{T}}(undef, N); q1_n = similar(q0_n); q2_n = similar(q0_n); q3_n = similar(q0_n); q4_n = similar(q0_n)
	r0_n = similar(q0_n); r1_n = similar(q0_n); r2_n = similar(q0_n); r3_n = similar(q0_n); r4_n = similar(q0_n)
	# Convention из статьи (Medvedev 2020): q^(k) = τ^(k+1)·∂_t^k q.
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
	# Линейное усреднение узел→мидлот (O(τ²)): робастно к boundary-jump.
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

function FNFT_Pade3_compute_derivative_storage(signal::AbstractVector{Complex{T}}, τ::T, κ::Int;
		midpoint_method::Symbol = :auto) where {T <: AbstractFloat}
	if midpoint_method == :auto
		mx = maximum(abs, signal)
		jump = abs(signal[end] - signal[1])
		midpoint_method = (mx > 0 && jump / mx < T(1e-3)) ? :fft : :grid_avg
	end

	if midpoint_method === :grid_avg
		return _grid_derivatives_then_avg(signal, τ, κ)
	end

	N = length(signal)
	M = N - 1
	@inline r_pair(v) = κ == 1 ? -conj(v) : conj(v)
	r_signal = Complex{T}[r_pair(s) for s in signal]

	qm, q1m, q2m, q3m, q4m = _midpoints_via_fft(signal, τ)
	rm, r1m, r2m, r3m, r4m = _midpoints_via_fft(r_signal, τ)

	q0 = similar(qm); q1 = similar(qm); q2 = similar(qm); q3 = similar(qm); q4 = similar(qm)
	r0 = similar(qm); r1 = similar(qm); r2 = similar(qm); r3 = similar(qm); r4 = similar(qm)
	# Convention из статьи (Medvedev 2020): q^(k) = τ^(k+1)·∂_t^k q.
	τ2 = τ * τ; τ3 = τ2 * τ; τ4 = τ3 * τ; τ5 = τ4 * τ
	@inbounds for k in 1:M
		q0[k] = τ * qm[k]
		q1[k] = τ2 * q1m[k]; q2[k] = τ3 * q2m[k]; q3[k] = τ4 * q3m[k]; q4[k] = τ5 * q4m[k]
		r0[k] = τ * rm[k]
		r1[k] = τ2 * r1m[k]; r2[k] = τ3 * r2m[k]; r3[k] = τ4 * r3m[k]; r4[k] = τ5 * r4m[k]
	end
	return DerivStorage(q0, q1, q2, q3, q4, r0, r1, r2, r3, r4)
end

function FNFT_Pade3_preallocate_memory(M::Int, T::Type{<:AbstractFloat})
	numbers_of_matrices_at_lvl = Int[]
	n = M
	while n > 1
		push!(numbers_of_matrices_at_lvl, n)
		n = (n + 1) ÷ 2
	end
	push!(numbers_of_matrices_at_lvl, 1)
	levels = length(numbers_of_matrices_at_lvl)
	# Pade3: leaf maxdeg = 21 (T_z degrees: T11=20, T12/T21=21, T22=20).
	maxdeg = 21
	mat_buffer = Vector{Vector{S_matrix{T}}}(undef, levels)
	for i in 1:levels
		nlvl = numbers_of_matrices_at_lvl[i]
		mat_buffer[i] = [mat_empty(T, 2^(i-1) * maxdeg) for _ in 1:nlvl]
	end
	tmp_cap = maxdeg * 2^(levels - 1)
	tmp_mat = mat_empty(T, tmp_cap)
	return mat_buffer, numbers_of_matrices_at_lvl, tmp_mat
end

function FNFT_Pade3_initialize_S_matrices!(
	ds::DerivStorage{T},
	mat_buffer::Vector{Vector{S_matrix{T}}},
	h::T,
) where {T <: AbstractFloat}
	M = length(mat_buffer[1])
	@assert M <= length(ds.q0) "mat_buffer[1] больше, чем DerivStorage"
	for k in 1:M
		q,  q1, q2, q3, q4 = ds.q0[k], ds.q1[k], ds.q2[k], ds.q3[k], ds.q4[k]
		r,  r1, r2, r3, r4 = ds.r0[k], ds.r1[k], ds.r2[k], ds.r3[k], ds.r4[k]
		# Pade3 (формулы (65)–(67), (69)).
		sc = SchemesZ.Pade3(q, q1, q2, q3, q4, r, r1, r2, r3, r4)
		sZ11 = poly_mul(sc.s, sc.Z11)
		T11_z = poly_add(sc.c, sZ11)
		T12_z = poly_mul(sc.s, sc.Z12)
		T21_z = poly_mul(sc.s, sc.Z21)
		T22_z = poly_sub(sc.c, sZ11)
		D = max(length(T11_z), length(T12_z), length(T21_z), length(T22_z), length(sc.d)) - 1
		N11, _ = SchemesZ.substitute_z_to_w(T11_z, h; D = D)
		N12, _ = SchemesZ.substitute_z_to_w(T12_z, h; D = D)
		N21, _ = SchemesZ.substitute_z_to_w(T21_z, h; D = D)
		N22, _ = SchemesZ.substitute_z_to_w(T22_z, h; D = D)
		set_poly_from_vec!(mat_buffer[1][k].a11, N11)
		set_poly_from_vec!(mat_buffer[1][k].a12, N12)
		set_poly_from_vec!(mat_buffer[1][k].a21, N21)
		set_poly_from_vec!(mat_buffer[1][k].a22, N22)
	end
	# Per-leaf нормировка (см. FNFT_Pade4 для обоснования).
	@inbounds for k in 1:M
		mk = _max_abs_in_S_matrix(mat_buffer[1][k])
		(mk > zero(T) && isfinite(mk)) && _scale_S_matrix!(mat_buffer[1][k], inv(mk))
	end
	return nothing
end

"""
Как `FNFT_Pade3_compute_S!`, но без хранения всех уровней дерева: только два слоя
(`prev` → `curr`), пик RAM **O(N)** по буферу S-матриц (как `FNFT_Cayley_compute_S_rolling!`).
"""
function FNFT_Pade3_compute_S_rolling!(
	prev::Vector{S_matrix{T}},
	numbers_of_matrices_at_lvl::Vector{Int},
	tmp_mat::S_matrix{T};
	matmul_mode::Symbol = :smart,
) where {T <: AbstractFloat}
	@assert matmul_mode === :smart || matmul_mode === :direct
	ws = FFTWorkspace(T, 1)
	sws = SMatrixFFTWorkspace(T, 1)
	maxdeg = 21
	for lvl in 2:length(numbers_of_matrices_at_lvl)
		curr_n = numbers_of_matrices_at_lvl[lvl]
		prev_n = numbers_of_matrices_at_lvl[lvl - 1]
		deg_cap = 2^(lvl - 1) * maxdeg
		curr = [mat_empty(T, deg_cap) for _ in 1:curr_n]
		for k in 1:curr_n
			left = 2 * k - 1
			right = left + 1
			if right <= prev_n
				A = prev[right]
				B = prev[left]
				C = curr[k]
				if matmul_mode === :direct
					matmul!(C, A, B, tmp_mat, ws)
				else
					matmul_smart!(C, A, B, tmp_mat, ws, sws)
				end
			else
				copy_s_matrix!(curr[k], prev[left])
			end
		end
		_normalize_level!(curr)
		prev = curr
	end
	return prev
end

function FNFT_Pade3_compute_S!(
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
		_normalize_level!(mat_buffer[lvl])
	end
	return nothing
end

function _eval_root_at_w_grid(coefs::Vector{Complex{T}}, ζ_vals::AbstractVector{<:Number}, h::T, τ::T;
                              m::Int = 12) where {T <: AbstractFloat}
	# Конформное отображение `z(w) = ih(1−w)/(1+w)` с `z = τζ` (статья Medvedev 2020,
	# eq. (60)) даёт `w = exp(2i·atan(τ·ζ/h))` на единичной окружности.
	xs = T[T(2) * atan(τ * real(ζ) / h) / T(2π) for ζ in ζ_vals]
	Lc = length(coefs)
	halfL = Lc ÷ 2
	plan = plan_nfft(-xs, (Lc,); m = m)
	raw = plan * coefs
	twoπ = T(2π)
	return Complex{T}[exp(im * twoπ * xs[j] * halfL) * raw[j] for j in eachindex(xs)]
end

"""
`compute_FNFT_Pade3(signal, T₁, T₂, ζ₁, ζ₂, Δζ, κ; h=15, nfft_m=12)` — fast `O(N log²N)`
`compute_FNFT_Pade3(...; tree_storage=:rolling)` — по умолчанию **скользящее** хранение
уровней (пик RAM O(N)); `tree_storage=:full` держит всё дерево в памяти (как раньше).

NFT через Padé n=3. Степень полинома листа D=21
(против 27 у Padé n=4) — лучше Float64-обусловленность, теоретическая сходимость `O(τ⁴)`.
"""
function compute_FNFT_Pade3(signal::AbstractVector{Complex{T}}, T₁::T, T₂::T, ζ₁::Complex{T},
								  ζ₂::Complex{T}, Δζ::Complex{T}, κ::Integer;
								  h::T = T(15), nfft_m::Int = 12,
								  midpoint_method::Symbol = :auto,
								  tree_storage::Symbol = :rolling,
								  matmul_mode::Symbol = :smart) where {T <: AbstractFloat}
	M = length(signal)
	M >= 2 || throw(ArgumentError("signal must have length ≥ 2"))
	(tree_storage === :full || tree_storage === :rolling) ||
		throw(ArgumentError("tree_storage must be :full or :rolling"))
	(matmul_mode === :smart || matmul_mode === :direct) ||
		throw(ArgumentError("matmul_mode must be :smart or :direct"))
	τ = (T₂ - T₁) / (M - 1)
	steps = M - 1
	κ_int = Int(κ)
	ds = FNFT_Pade3_compute_derivative_storage(signal, τ, κ_int; midpoint_method = midpoint_method)
	maxdeg = 21
	S = if tree_storage === :rolling
		lvls = Int[]
		n = steps
		while n > 1
			push!(lvls, n)
			n = (n + 1) ÷ 2
		end
		push!(lvls, 1)
		levels = length(lvls)
		tmp_cap = maxdeg * 2^(levels - 1)
		tmp_mat = mat_empty(T, tmp_cap)
		leaves = [mat_empty(T, maxdeg) for _ in 1:steps]
		mat_one = Vector{Vector{S_matrix{T}}}(undef, 1)
		mat_one[1] = leaves
		FNFT_Pade3_initialize_S_matrices!(ds, mat_one, h)
		_normalize_level!(leaves)
		prev = FNFT_Pade3_compute_S_rolling!(leaves, lvls, tmp_mat; matmul_mode = matmul_mode)
		prev[1]
	else
		mat_buffer, lvls, tmp_mat = FNFT_Pade3_preallocate_memory(steps, T)
		# `h` передаётся как есть (безразмерный параметр substitution `z(w) = ih(1−w)/(1+w)`,
		# где `z = τζ`). Это согласуется со статьёй (Medvedev 2020), eq. (60).
		FNFT_Pade3_initialize_S_matrices!(ds, mat_buffer, h)
		_normalize_level!(mat_buffer[1])
		FNFT_Pade3_compute_S!(mat_buffer, lvls, tmp_mat)
		mat_buffer[end][1]
	end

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

end # module FNFT_Pade3
