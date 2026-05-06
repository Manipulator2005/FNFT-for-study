module FNFT_Pade4

include(joinpath(@__DIR__, "..", "include", "fft_setup.jl"))
using .FFT_setup: FFTWorkspace

include(joinpath(@__DIR__, "..", "include", "Polynomials.jl"))
using .Polynomials: Polynomial, Polynomial_empty_with_degree, czt

include(joinpath(@__DIR__, "..", "include", "S_matrix.jl"))
using .SMatrix: S_matrix, copy_s_matrix!, matmul!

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
    
    qp = zeros(Complex{T}, N + 4)
    qp[3:end-2] .= signal
    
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

function FNFT_Pade4_initialize_S_matrices!(
	ds::DerivStorage{T},
	mat_buffer::Vector{Vector{S_matrix{T}}},
	h::T,
) where {T <: AbstractFloat}
	M = length(ds.q0)
	for k in 1:M
		P11, P12, P21, P22 = build_step_polynomials(ds, k, h)
		set_poly_from_vec!(mat_buffer[1][k].a11, P11)
		set_poly_from_vec!(mat_buffer[1][k].a12, P12)
		set_poly_from_vec!(mat_buffer[1][k].a21, P21)
		set_poly_from_vec!(mat_buffer[1][k].a22, P22)
	end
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
	end
	return nothing
end

function compute_FNFT_Pade4(signal::AbstractVector{Complex{T}}, T₁::T, T₂::T, ζ₁::Complex{T}, 
						    ζ₂::Complex{T}, Δζ::Complex{T}, κ::Integer; h::T = T(15)) where {T <: AbstractFloat}
	M = length(signal)
	M >= 2 || throw(ArgumentError("signal must have length ≥ 2"))
	τ = (T₂ - T₁) / (M - 1)
	steps = M - 1
	κ_int = Int(κ)
	# Storage of derivatives
	ds = FNFT_Pade4_compute_derivative_storage(signal, τ, κ_int)
	# preallocate memory for matrix tree (one leaf matrix per interval between samples)
	mat_buffer, lvls, tmp_mat = FNFT_Pade4_preallocate_memory(steps, T)
	# initialize matrices in matrix tree
	FNFT_Pade4_initialize_S_matrices!(ds, mat_buffer, h * τ)
	# multiply matrices in the tree
	FNFT_Pade4_compute_S!(mat_buffer, lvls, tmp_mat)
	# result matrix
	S = mat_buffer[end][1]
	ζ_vals = ζ₁ .+ (0:(M - 1)) .* Δζ
	hp = M
	θ(i) = T(2) * atan(ζ_vals[i] / Complex{T}(h))
	Δθ = θ(2) - θ(1)

	α = exp(im * θ(1))
	c = exp(im * Δθ)
	a::Vector{Complex{T}} = czt(S.a11.coeffs[1:(S.a11.deg + 1)], α, c, hp)
	b::Vector{Complex{T}} = czt(S.a21.coeffs[1:(S.a21.deg + 1)], α, c, hp)
	
	phase_a = exp(im * ζ₁ * (T₂ - T₁))
	phase_b = exp(im * ζ₁ * (-T₂ - T₁))
	phase_a_step = exp(im * Δζ * (T₂ - T₁))
	phase_b_step = exp(im * Δζ * (-T₂ - T₁))
	@inbounds for k in 1:hp
		a[k] *= phase_a
		b[k] *= phase_b
		phase_a *= phase_a_step
		phase_b *= phase_b_step
	end

	ρ = similar(b)
	τ2 = eps(T)
	@inbounds for k in eachindex(a)
		# Regularized ratio b/a to avoid spikes near zeros of a.
		den = abs2(a[k]) + τ2
		ρ[k] = b[k] * conj(a[k]) / den
	end

	return ρ
end

end # module FNFT_Pade4
