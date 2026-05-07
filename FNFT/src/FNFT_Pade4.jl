module FNFT_Pade4

include(joinpath(@__DIR__, "..", "include", "fft_setup.jl"))
using .FFT_setup: FFTWorkspace

include(joinpath(@__DIR__, "..", "include", "Polynomials.jl"))
using .Polynomials: Polynomial, Polynomial_empty_with_degree, czt

include(joinpath(@__DIR__, "..", "include", "S_matrix.jl"))
using .SMatrix: S_matrix, copy_s_matrix!, matmul!

include(joinpath(@__DIR__, "Schemes_Z.jl"))
import .SchemesZ

export compute_FNFT_Pade4, FNFT_Pade4_compute_derivative_storage, FNFT_Pade4_preallocate_memory, FNFT_Pade4_initialize_S_matrices!, FNFT_Pade4_compute_S!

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

function derivatives_5pt(qm2, qm1, q0, qp1, qp2, τ::T) where {T <: AbstractFloat}
	invτ = one(T) / τ
	invτ2 = invτ * invτ
	q1 = (-qp2 + T(8) * qp1 - T(8) * qm1 + qm2) * (invτ / T(12))
	q2 = (-qp2 + T(16) * qp1 - T(30) * q0 + T(16) * qm1 - qm2) * (invτ2 / T(12))
	q3 = (qp2 - T(2) * qp1 + T(2) * qm1 - qm2) * (invτ2 * invτ / T(2))
	q4 = (qp2 - T(4) * qp1 + T(6) * q0 - T(4) * qm1 + qm2) * (invτ2 * invτ2)
	return q1, q2, q3, q4
end

function FNFT_Pade4_compute_derivative_storage(signal::AbstractVector{Complex{T}}, τ::T, κ::Int) where {T <: AbstractFloat}
    N = length(signal)
    q0 = Vector{Complex{T}}(undef, N)
    q1 = similar(q0); q2 = similar(q0); q3 = similar(q0); q4 = similar(q0)
    r0 = similar(q0); r1 = similar(q0); r2 = similar(q0); r3 = similar(q0); r4 = similar(q0)
    
    @inline r_pair(v) = κ == 1 ? -conj(v) : conj(v)
    
    # Padding значениями на границе (clamped extrapolation): для постоянных
    # участков сигнала это даёт ровно нулевые производные (стенсил из {qc, …, qc} → 0),
    # тогда как zero-padding дал бы нефизические большие q^(j) и портил точность
    # на разрывных импульсах (прямоугольник). Для гладких сигналов (sech) на крае
    # signal ≈ 0 и оба варианта дают близкий результат.
    qp = Vector{Complex{T}}(undef, N + 4)
    qp[3:end-2] .= signal
    qp[1] = signal[1]; qp[2] = signal[1]
    qp[end-1] = signal[end]; qp[end] = signal[end]
    
    for k in 1:N
        idx = k + 2
        qm2, qm1, qc, qp1, qp2 = qp[idx-2], qp[idx-1], qp[idx], qp[idx+1], qp[idx+2]
        
        rm2, rm1, rc, rp1, rp2 = r_pair(qm2), r_pair(qm1), r_pair(qc), r_pair(qp1), r_pair(qp2)
        
        qd1, qd2, qd3, qd4 = derivatives_5pt(qm2, qm1, qc, qp1, qp2, τ)
        rd1, rd2, rd3, rd4 = derivatives_5pt(rm2, rm1, rc, rp1, rp2, τ)
        
        q0[k] = τ * qc
        q1[k] = τ * qd1; q2[k] = τ * qd2; q3[k] = τ * qd3; q4[k] = τ * qd4
        
        r0[k] = τ * rc
        r1[k] = τ * rd1; r2[k] = τ * rd2; r3[k] = τ * rd3; r4[k] = τ * rd4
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
	# algorithm const value
	maxdeg = 54
	mat_buffer = Vector{Vector{S_matrix{T}}}(undef, levels)
	for i in 1:levels
		nlvl = numbers_of_matrices_at_lvl[i]
		mat_buffer[i] = [mat_empty(T, 2^(i-1) * maxdeg) for _ in 1:nlvl]
	end
	tmp_cap = maxdeg * 2^(levels - 1)
	tmp_mat = mat_empty(T, tmp_cap)
	return mat_buffer, numbers_of_matrices_at_lvl, tmp_mat
end

function build_step_polynomials(ds::DerivStorage{T}, k::Int, h::T) where {T <: AbstractFloat}
	q = ds.q0[k]; q1 = ds.q1[k]; q2 = ds.q2[k]; q3 = ds.q3[k]; q4 = ds.q4[k]
	r = ds.r0[k]; r1 = ds.r1[k]; r2 = ds.r2[k]; r3 = ds.r3[k]; r4 = ds.r4[k]
	A2 = (r * q1 - q * r1) / T(180)
	B = one(Complex{T}) - (r * q2 + q * r2) / T(360) + (q1 * r1) / T(60)
	C = ((T(15) - q * r) * (r * q1 - q * r1)) / T(180) + (r * q3 - q * r3 + q1 * r2 - r1 * q2) / T(480)
	D3 = q1 / T(90)
	D2 = q2 / T(180)
	D1 = -(q1 / T(6) + q3 / T(240) - q * r * q1 / T(90))
	D0 = q * ((r * q2 - q * r2) / T(360) + (q * r1 - r * q1) * q1 / T(120) + q2 / T(24) + q4 / T(1920))
	E3 = -r1 / T(90)
	E2 = r2 / T(180)
	E1 = r1 / T(6) + r3 / T(240) - q * r * r1 / T(90)
	E0 = r * ((q * r2 - r * q2) / T(360) + (r * q1 - q * r1) * r1 / T(120) + r2 / T(24) + r4 / T(1920))

	hc = Complex{T}(h)
	h2 = hc * hc
	h3 = h2 * hc
	onepw = Complex{T}[one(Complex{T}), one(Complex{T})]
	onepw2 = poly_pow(onepw, 2)
	onepw6 = poly_pow(onepw, 6)
	onepw12 = poly_pow(onepw, 12)
	onepw15 = poly_pow(onepw, 15)
	onepw16 = poly_pow(onepw, 16)
	onepw24 = poly_pow(onepw, 24)
	onepw36 = poly_pow(onepw, 36)
	onepw48 = poly_pow(onepw, 48)

	N11 = poly_w2(C - hc * B - h2 * A2, 
				  T(2) * (C + h2 * A2), 
				  C + hc * B - h2 * A2)
	N12 = poly_w3(-D3 * h3 + D2 * h2 - D1 * hc + D0, 
				  T(3) * D3 * h3 - D2 * h2 - D1 * hc + T(3) * D0, 
				  -T(3) * D3 * h3 - D2 * h2 + D1 * hc + T(3) * D0, 
				  D3 * h3 + D2 * h2 + D1 * hc + D0)
	N21 = poly_w3(-E3*h3 + E2*h2 - E1*hc + E0,
            	  T(3)*E3*h3 - E2*h2 - E1*hc + T(3)*E0,
              	  -T(3)*E3*h3 - E2*h2 + E1*hc + T(3)*E0,
              	  E3*h3 + E2*h2 + E1*hc + E0)

	Nλ = poly_add(poly_mul(onepw2, poly_mul(N11, N11)), poly_mul(N12, N21))
	Nλ2 = poly_mul(Nλ, Nλ)
	Nλ3 = poly_mul(Nλ2, Nλ)
	Nλ4 = poly_mul(Nλ3, Nλ)
	Nλ6 = poly_mul(Nλ4, Nλ2)
	Nλ8 = poly_mul(Nλ4, Nλ4)

	Pnum_c = poly_add(
		poly_add(onepw48, poly_scale(poly_mul(Nλ2, onepw36), Complex{T}(T(13) / T(28)))),
		poly_add(
			poly_scale(poly_mul(Nλ4, onepw24), Complex{T}(T(289) / T(11760))),
			poly_add(
				poly_scale(poly_mul(Nλ6, onepw12), Complex{T}(T(19) / T(70560))),
				poly_scale(Nλ8, Complex{T}(T(1) / T(2822400))),
			),
		),
	)
	Pnum_s = poly_add(
		poly_add(onepw36, poly_scale(poly_mul(Nλ2, onepw24), Complex{T}(T(11) / T(84)))),
		poly_add(
			poly_scale(poly_mul(Nλ4, onepw12), Complex{T}(T(37) / T(11760))),
			poly_scale(Nλ6, Complex{T}(T(1) / T(70560))),
		),
	)
	P11 = poly_add(poly_mul(Pnum_c, Nλ), poly_mul(poly_mul(Pnum_s, N11), onepw16))
	P12 = poly_mul(poly_mul(Pnum_s, N12), onepw15)
	P21 = poly_mul(poly_mul(Pnum_s, N21), onepw15)
	P22 = poly_sub(poly_mul(Pnum_c, Nλ), poly_mul(poly_mul(Pnum_s, N11), onepw16))
	return P11, P12, P21, P22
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
	h::T;
	d_polys::Union{Nothing, Vector{Vector{Complex{T}}}} = nothing,
) where {T <: AbstractFloat}
	# `ds.q*[k]` хранит значения и производные на узлах сетки (`length = N`).
	# Интервалов в дереве `M = N − 1`.
	#
	# Стратегия: на каждом интервале `k` берём значения `q^(j), r^(j)` с **узла
	# k** (а не среднее по соседним) — это локализует артефакты конечных разностей
	# около границ сигнала ровно ≤2 интервалами от каждого края (а не размазывает
	# их усреднением). Для постоянных сигналов `clamped extrapolation` в
	# `derivatives_5pt` даёт нулевые производные внутри, и схема **точно**
	# воспроизводит exp(τ·M).
	#
	# Если передан `d_polys`, дополнительно сохраняются полиномы общего
	# знаменателя `d_k(w)` (после подстановки z→w с тем же D, что и для числителей).
	M = length(mat_buffer[1])
	@assert M + 1 <= length(ds.q0) "mat_buffer[1] больше, чем число интервалов в сетке"
	if d_polys !== nothing
		resize!(d_polys, M)
	end
	for k in 1:M
		# Среднее по соседним узлам — приближение значений в центре интервала с
		# точностью O(τ²). Для постоянных сигналов с clamped-padding производные
		# внутри = 0 точно, а на границе среднее даёт корректный «полу-нуль».
		q  = (ds.q0[k] + ds.q0[k + 1]) / 2
		q1 = (ds.q1[k] + ds.q1[k + 1]) / 2
		q2 = (ds.q2[k] + ds.q2[k + 1]) / 2
		q3 = (ds.q3[k] + ds.q3[k + 1]) / 2
		q4 = (ds.q4[k] + ds.q4[k + 1]) / 2
		r  = (ds.r0[k] + ds.r0[k + 1]) / 2
		r1 = (ds.r1[k] + ds.r1[k + 1]) / 2
		r2 = (ds.r2[k] + ds.r2[k + 1]) / 2
		r3 = (ds.r3[k] + ds.r3[k + 1]) / 2
		r4 = (ds.r4[k] + ds.r4[k + 1]) / 2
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
		if d_polys !== nothing
			d_w, _ = SchemesZ.substitute_z_to_w(sc.d, h; D = D)
			d_polys[k] = d_w
		end
	end
	return nothing
end

function FNFT_Pade4_compute_S!(
	mat_buffer::Vector{Vector{S_matrix{T}}},
	numbers_of_matrices_at_lvl::Vector{Int},
	tmp_mat::S_matrix{T},
) where {T <: AbstractFloat}
	ws = FFTWorkspace(T, 1)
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
				matmul!(C, A, B, tmp_mat, ws)
			else
				copy_s_matrix!(mat_buffer[lvl][k], mat_buffer[lvl - 1][left])
			end
		end
		# После уровня — нормировка одной константой по всем матрицам уровня.
		_normalize_level!(mat_buffer[lvl])
	end
	return nothing
end

"""Горнер для полинома `c[1] + c[2]·w + ⋯ + c[d+1]·w^d` (восходящий порядок)."""
@inline function _eval_horner_asc(coeffs::AbstractVector{Complex{T}}, deg::Int, w::Complex{T}) where {T <: AbstractFloat}
	deg < 0 && return zero(Complex{T})
	@inbounds s = coeffs[deg + 1]
	@inbounds for i in deg:-1:1
		s = muladd(w, s, coeffs[i])
	end
	return s
end

"""
`compute_FNFT_Pade4(signal, T₁, T₂, ζ₁, ζ₂, Δζ, κ; h=15)` — вычисление коэффициента
отражения `ρ(ζ)` на сетке `ζ_k = ζ₁ + k·Δζ`, k=0..M−1.

Используется выбранная схема Padé n=4 (формулы (65)–(70)). Каждый лист дерева
матриц `mat_buffer[1][k]` хранит **четыре числителя** полиномной T-матрицы интервала
`[t_k, t_{k+1}]` после подстановки `z = ih(1−w)/(1+w)` — см.
`FNFT_Pade4_initialize_S_matrices!`. Общий знаменатель одинаков для всех элементов
матрицы и сокращается в `ρ = b/a`, поэтому не нужен.

Композиция матриц выполняется *поточечно по ζ*: для каждой ζ-точки вычисляется
`w_k = exp(2i·atan(ζ_k/h))`, затем по цепочке листьев `T_total(ζ_k) = T_M·…·T_1`,
и `ρ = T_total[2,1] / T_total[1,1]`. Это даёт численно стабильный результат
(в отличие от наивного fast-composition, где итоговый полином имеет степень
`24·M` и теряет точность из-за катастрофической отмены при свёртке коэффициентов).

Сложность: `O(M²)` — M листьев × M точек ζ × константа на лист (Horner для
полинома степени 24 + матричное умножение 2×2). Структура листьев (`S_k = T̂_k(w)`)
повторно используется без изменений.
"""
function compute_FNFT_Pade4(signal::AbstractVector{Complex{T}}, T₁::T, T₂::T, ζ₁::Complex{T},
						    ζ₂::Complex{T}, Δζ::Complex{T}, κ::Integer; h::T = T(15)) where {T <: AbstractFloat}
	M = length(signal)
	M >= 2 || throw(ArgumentError("signal must have length ≥ 2"))
	τ = (T₂ - T₁) / (M - 1)
	steps = M - 1
	κ_int = Int(κ)
	ds = FNFT_Pade4_compute_derivative_storage(signal, τ, κ_int)
	# Заполняем листья дерева (числители T̂_k(w)) и полиномы знаменателя d_k(w).
	mat_buffer, _lvls, _tmp = FNFT_Pade4_preallocate_memory(steps, T)
	d_polys = Vector{Vector{Complex{T}}}(undef, 0)
	FNFT_Pade4_initialize_S_matrices!(ds, mat_buffer, h * τ; d_polys = d_polys)
	leaves = mat_buffer[1]

	ζ_vals = ζ₁ .+ (0:(M - 1)) .* Δζ
	a_total = Vector{Complex{T}}(undef, M)
	b_total = Vector{Complex{T}}(undef, M)
	@inbounds for kζ in 1:M
		w = exp(2 * im * atan(ζ_vals[kζ] / Complex{T}(h)))
		# T_total = T_M · T_{M-1} · ⋯ · T_1, аккумулируем как 2×2 матрицу чисел.
		a11_acc = one(Complex{T});  a12_acc = zero(Complex{T})
		a21_acc = zero(Complex{T}); a22_acc = one(Complex{T})
		for j in steps:-1:1
			S = leaves[j]
			# Числитель T̂_j(w) — 4 значения в точке `w` (Horner).
			n11 = _eval_horner_asc(S.a11.coeffs, S.a11.deg, w)
			n12 = _eval_horner_asc(S.a12.coeffs, S.a12.deg, w)
			n21 = _eval_horner_asc(S.a21.coeffs, S.a21.deg, w)
			n22 = _eval_horner_asc(S.a22.coeffs, S.a22.deg, w)
			# Знаменатель d_j(w). Для T_j = T̂_j / d_j получим |det T_j| ≈ 1.
			d_w = d_polys[j]
			d_val = _eval_horner_asc(d_w, length(d_w) - 1, w)
			inv_d = inv(d_val)
			t11 = n11 * inv_d; t12 = n12 * inv_d
			t21 = n21 * inv_d; t22 = n22 * inv_d
			# (a_acc) ← (a_acc)·T_j
			m11 = a11_acc * t11 + a12_acc * t21
			m12 = a11_acc * t12 + a12_acc * t22
			m21 = a21_acc * t11 + a22_acc * t21
			m22 = a21_acc * t12 + a22_acc * t22
			a11_acc = m11; a12_acc = m12
			a21_acc = m21; a22_acc = m22
		end
		a_total[kζ] = a11_acc
		b_total[kζ] = a21_acc
	end

	# Фазовый сдвиг (поправка на нецентрированный временной интервал [T₁, T₂]).
	phase_a = exp(im * ζ₁ * (T₂ - T₁))
	phase_b = exp(im * ζ₁ * (-T₂ - T₁))
	phase_a_step = exp(im * Δζ * (T₂ - T₁))
	phase_b_step = exp(im * Δζ * (-T₂ - T₁))
	@inbounds for k in 1:M
		a_total[k] *= phase_a
		b_total[k] *= phase_b
		phase_a *= phase_a_step
		phase_b *= phase_b_step
	end

	ρ = similar(b_total)
	τ2 = eps(T)
	@inbounds for k in eachindex(a_total)
		den = abs2(a_total[k]) + τ2
		ρ[k] = b_total[k] * conj(a_total[k]) / den
	end
	return ρ
end

end # module FNFT_Pade4
