module ZS_fast_w

include(joinpath(@__DIR__, "..", "include", "fft_setup.jl"))
using .FFT_setup: FFTWorkspace

include(joinpath(@__DIR__, "..", "include", "Polynomials.jl"))
using .Polynomials: Polynomial, Polynomial_empty_with_degree, add!, copy_polynomial!, mul!

include(joinpath(@__DIR__, "..", "include", "S_matrix.jl"))
using .SMatrix: S_matrix, matmul!, copy_s_matrix!

export fast_scatter_w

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

@inline function set_poly_from_vec!(p::Polynomial{T}, c::Vector{Complex{T}}, deg_cap::Int) where {T <: AbstractFloat}
	d = min(length(c) - 1, deg_cap)
	p.deg = d
	@inbounds for i in 1:(d + 1)
		p.coeffs[i] = c[i]
	end
	return p
end

@inline function maxabs_poly(p::Polynomial{T}) where {T <: AbstractFloat}
	m = zero(T)
	@inbounds for i in 1:(p.deg + 1)
		m = max(m, abs(p.coeffs[i]))
	end
	return m
end

function rescale_node!(
	M::S_matrix{T},
	Q::Polynomial{T},
) where {T <: AbstractFloat}
	s = max(maxabs_poly(M.a11), maxabs_poly(M.a12))
	s = max(s, max(maxabs_poly(M.a21), maxabs_poly(M.a22)))
	s = max(s, maxabs_poly(Q))
	if s <= one(T) || !isfinite(s)
		return nothing
	end
	invs = inv(Complex{T}(s))
	@inbounds for p in (M.a11, M.a12, M.a21, M.a22, Q)
		for i in 1:(p.deg + 1)
			p.coeffs[i] *= invs
		end
	end
	return nothing
end

@inline function poly_eval(c::AbstractVector{Complex{T}}, z::Complex{T}) where {T <: AbstractFloat}
	v = zero(Complex{T})
	@inbounds for k in length(c):-1:1
		v = v * z + c[k]
	end
	return v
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

function preallocate_memory(M::Int, T::Type{<:AbstractFloat}, deg_cap::Int)
	numbers_of_matrices_at_lvl = Int[]
	n = M
	while n > 1
		push!(numbers_of_matrices_at_lvl, n)
		n = (n + 1) ÷ 2
	end
	push!(numbers_of_matrices_at_lvl, 1)
	levels = length(numbers_of_matrices_at_lvl)
	maxdeg = max(64, deg_cap + 4)
	mat_buffer = Vector{Vector{S_matrix{T}}}(undef, levels)
	q_buffer = Vector{Vector{Polynomial{T}}}(undef, levels)
	for i in 1:levels
		nlvl = numbers_of_matrices_at_lvl[i]
		mat_buffer[i] = [mat_empty(T, maxdeg) for _ in 1:nlvl]
		q_buffer[i] = [Polynomial_empty_with_degree(maxdeg, T) for _ in 1:nlvl]
	end
	tmp_mat = mat_empty(T, maxdeg)
	tmp_q = Polynomial_empty_with_degree(maxdeg, T)
	return mat_buffer, q_buffer, numbers_of_matrices_at_lvl, tmp_mat, tmp_q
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

function compute_derivative_storage(signal::AbstractVector{Complex{T}}, τ::T, κ::Int) where {T <: AbstractFloat}
	N = length(signal)
	M = N - 1
	q0 = Vector{Complex{T}}(undef, M)
	q1 = similar(q0); q2 = similar(q0); q3 = similar(q0); q4 = similar(q0)
	r0 = similar(q0); r1 = similar(q0); r2 = similar(q0); r3 = similar(q0); r4 = similar(q0)
	@inline r_pair(v) = κ == 1 ? -conj(v) : conj(v)
	for k in 1:M
		im2 = clamp(k - 2, 1, N)
		im1 = clamp(k - 1, 1, N)
		i0 = clamp(k, 1, N)
		ip1 = clamp(k + 1, 1, N)
		ip2 = clamp(k + 2, 1, N)
		qm2, qm1, qc, qp1, qp2 = signal[im2], signal[im1], signal[i0], signal[ip1], signal[ip2]
		rm2, rm1, rc, rp1, rp2 = r_pair(qm2), r_pair(qm1), r_pair(qc), r_pair(qp1), r_pair(qp2)
		qcτ = τ * qc
		rcτ = τ * rc
		qd1, qd2, qd3, qd4 = derivatives_5pt(τ * qm2, τ * qm1, τ * qc, τ * qp1, τ * qp2, τ)
		rd1, rd2, rd3, rd4 = derivatives_5pt(τ * rm2, τ * rm1, τ * rc, τ * rp1, τ * rp2, τ)
		q0[k] = qcτ; q1[k] = qd1; q2[k] = qd2; q3[k] = qd3; q4[k] = qd4
		r0[k] = rcτ; r1[k] = rd1; r2[k] = rd2; r3[k] = rd3; r4[k] = rd4
	end
	return DerivStorage(q0, q1, q2, q3, q4, r0, r1, r2, r3, r4)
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
	D0 = q + q * (r * q2 - q * r2) / T(360) + (q * r1 - r * q1) * q1 / T(120) + q2 / T(24) + q4 / T(1920)
	E3 = -r1 / T(90)
	E2 = r2 / T(180)
	E1 = r1 / T(6) + r3 / T(240) - q * r * r1 / T(90)
	E0 = r + r * (q * r2 - r * q2) / T(360) + (r * q1 - q * r1) * r1 / T(120) + r2 / T(24) + r4 / T(1920)

	hc = Complex{T}(h)
	h2 = hc * hc
	h3 = h2 * hc
	onepw = Complex{T}[one(Complex{T}), one(Complex{T})]
	onepw2 = poly_pow(onepw, 2)
	onepw6 = poly_pow(onepw, 6)
	onepw10 = poly_pow(onepw, 10)
	onepw12 = poly_pow(onepw, 12)
	onepw18 = poly_pow(onepw, 18)
	onepw24 = poly_pow(onepw, 24)

	N11 = poly_w2(C + hc * B - h2 * A2, T(2) * (C + h2 * A2), C - hc * B - h2 * A2)
	N12 = poly_w3(D3 * h3 + D2 * h2 + D1 * hc + D0, -T(3) * D3 * h3 - D2 * h2 + D1 * hc + T(3) * D0, T(3) * D3 * h3 - D2 * h2 - D1 * hc + T(3) * D0, -D3 * h3 + D2 * h2 - D1 * hc + D0)
	N21 = poly_w3(E3 * h3 + E2 * h2 + E1 * hc + E0, -T(3) * E3 * h3 - E2 * h2 + E1 * hc + T(3) * E0, T(3) * E3 * h3 - E2 * h2 - E1 * hc + T(3) * E0, -E3 * h3 + E2 * h2 - E1 * hc + E0)

	Nλ = poly_add(poly_mul(onepw2, poly_mul(N11, N11)), poly_mul(N12, N21))
	Nλ2 = poly_mul(Nλ, Nλ)
	Nλ3 = poly_mul(Nλ2, Nλ)
	Nλ4 = poly_mul(Nλ3, Nλ)

	D = poly_add(
		poly_sub(
			poly_add(onepw24, poly_scale(poly_mul(Nλ2, onepw12), Complex{T}(T(3) / T(3920)))),
			poly_scale(poly_mul(Nλ, onepw18), Complex{T}(T(1) / T(28))),
		),
		poly_sub(
			poly_scale(Nλ4, Complex{T}(T(1) / T(2822400))),
			poly_scale(poly_mul(Nλ3, onepw6), Complex{T}(T(1) / T(70560))),
		),
	)
	Cpoly = poly_add(
		poly_add(onepw24, poly_scale(poly_mul(Nλ, onepw18), Complex{T}(T(13) / T(28)))),
		poly_add(
			poly_scale(poly_mul(Nλ2, onepw12), Complex{T}(T(289) / T(11760))),
			poly_add(
				poly_scale(poly_mul(Nλ3, onepw6), Complex{T}(T(19) / T(70560))),
				poly_scale(Nλ4, Complex{T}(T(1) / T(2822400))),
			),
		),
	)
	Snum = poly_add(
		poly_add(onepw18, poly_scale(poly_mul(Nλ, onepw12), Complex{T}(T(11) / T(84)))),
		poly_add(
			poly_scale(poly_mul(Nλ2, onepw6), Complex{T}(T(37) / T(11760))),
			poly_scale(Nλ3, Complex{T}(T(1) / T(70560))),
		),
	)
	Q = poly_mul(Nλ, D)
	P11 = poly_add(poly_mul(Cpoly, Nλ), poly_mul(poly_mul(Snum, N11), onepw10))
	P12 = poly_mul(poly_mul(Snum, N12), poly_pow(onepw, 9))
	P21 = poly_mul(poly_mul(Snum, N21), poly_pow(onepw, 9))
	P22 = poly_sub(poly_mul(Cpoly, Nλ), poly_mul(poly_mul(Snum, N11), onepw10))
	return P11, P12, P21, P22, Q
end

function initialize_S_matrices!(
	ds::DerivStorage{T},
	mat_buffer::Vector{Vector{S_matrix{T}}},
	q_buffer::Vector{Vector{Polynomial{T}}},
	h::T,
	deg_cap::Int,
) where {T <: AbstractFloat}
	M = length(ds.q0)
	for k in 1:M
		P11, P12, P21, P22, Q = build_step_polynomials(ds, k, h)
		set_poly_from_vec!(mat_buffer[1][k].a11, P11, deg_cap)
		set_poly_from_vec!(mat_buffer[1][k].a12, P12, deg_cap)
		set_poly_from_vec!(mat_buffer[1][k].a21, P21, deg_cap)
		set_poly_from_vec!(mat_buffer[1][k].a22, P22, deg_cap)
		set_poly_from_vec!(q_buffer[1][k], Q, deg_cap)
		rescale_node!(mat_buffer[1][k], q_buffer[1][k])
	end
end

function compute_S!(
	mat_buffer::Vector{Vector{S_matrix{T}}},
	q_buffer::Vector{Vector{Polynomial{T}}},
	numbers_of_matrices_at_lvl::Vector{Int},
	tmp_mat::S_matrix{T},
	tmp_q::Polynomial{T},
	deg_cap::Int,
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
				C.a11.deg = min(C.a11.deg, deg_cap)
				C.a12.deg = min(C.a12.deg, deg_cap)
				C.a21.deg = min(C.a21.deg, deg_cap)
				C.a22.deg = min(C.a22.deg, deg_cap)
				mul!(q_buffer[lvl][k], q_buffer[lvl - 1][right], q_buffer[lvl - 1][left], ws)
				q_buffer[lvl][k].deg = min(q_buffer[lvl][k].deg, deg_cap)
				rescale_node!(C, q_buffer[lvl][k])
			else
				copy_s_matrix!(mat_buffer[lvl][k], mat_buffer[lvl - 1][left])
				copy_polynomial!(q_buffer[lvl][k], q_buffer[lvl - 1][left])
			end
		end
	end
	return nothing
end

function fast_scatter_w(
	ρ::AbstractVector{Complex{T}},
	ζ_vals::AbstractVector{Complex{T}},
	signal::AbstractVector{Complex{T}},
	T₁::T, T₂::T, τ::T, κ::Int;
	h::T = T(15),
	dleaf::Int = 16,
	den_deg::Int = 8,
	deg_cap::Int = 2048,
	scheme::Symbol = :exp_pade4,
	zs_transition_matrix_fn = nothing,
) where {T <: AbstractFloat}
	length(ρ) == length(ζ_vals) || throw(DimensionMismatch("ρ, ζ_vals"))
	length(signal) >= 2 || throw(ArgumentError("signal must have length ≥ 2"))
	scheme == :exp_pade4 || throw(ArgumentError("fast_scatter_w supports only :exp_pade4"))
	_ = dleaf
	_ = den_deg
	_ = zs_transition_matrix_fn

	ds = compute_derivative_storage(signal, τ, κ)
	M = length(signal) - 1
	mat_buffer, q_buffer, lvls, tmp_mat, tmp_q = preallocate_memory(M, T, deg_cap)
	initialize_S_matrices!(ds, mat_buffer, q_buffer, h, deg_cap)
	compute_S!(mat_buffer, q_buffer, lvls, tmp_mat, tmp_q, deg_cap)
	S = mat_buffer[end][1]
	Q = q_buffer[end][1]

	τhalf = τ / T(2)
	phase_base = Complex{T}(-2im) * (T₂ - τhalf)
	τden = eps(T)
	for ix in eachindex(ρ)
		ζ = ζ_vals[ix]
		w = (Complex{T}(im * h) - ζ) / (Complex{T}(im * h) + ζ)
		a_num = poly_eval(view(S.a11.coeffs, 1:(S.a11.deg + 1)), w)
		b_num = poly_eval(view(S.a21.coeffs, 1:(S.a21.deg + 1)), w)
		q_den = poly_eval(view(Q.coeffs, 1:(Q.deg + 1)), w)
		a = a_num / (q_den + Complex{T}(τden))
		b = b_num / (q_den + Complex{T}(τden))
		den = abs(a) <= sqrt(τden) ? Complex{T}(τden) : a
		ρ[ix] = (b / den) * exp(phase_base * ζ)
	end
	return ρ
end

end # module ZS_fast_w
