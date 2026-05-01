module FNFT
using FFTW
using LinearAlgebra

include("../include/fft_setup.jl")
using .FFT_setup

include("../include/Polynomials.jl")
using .Polynomials

include("../include/S_matrix.jl")
using .SMatrix

export compute_FNFT_AL

function upsample_signal_linear(signal::AbstractVector{Complex{T}}, factor::Int) where {T <: AbstractFloat}
	if factor <= 1
		return collect(signal)
	end
	N = length(signal)
	Nf = N * factor
	out = Vector{Complex{T}}(undef, Nf)
	scale = (N - 1) / (Nf - 1)
	@inbounds for i in 1:Nf
		x = (i - 1) * scale
		j = floor(Int, x) + 1
		if j >= N
			out[i] = signal[end]
		else
			w = T(x - (j - 1))
			out[i] = signal[j] * (one(T) - w) + signal[j + 1] * w
		end
	end
	return out
end

function preallocate_memory(M::Int, T::Type{<:AbstractFloat})
	tmp_mat = S_matrix_empty_m_degree(M, T)
	# ---------------------------------------------------------------
	# compute the number of matrices at each level of the multiplication tree
	# example: for M=8, numbers_of_matrices_at_lvl = [8, 4, 2, 1]
	numbers_of_matrices_at_lvl = Vector{Int}()
	n::Int = M
	while n > 1
		push!(numbers_of_matrices_at_lvl, n)
		n = (n+1) ÷ 2 # integer division with rounding up
	end
	push!(numbers_of_matrices_at_lvl, 1) # add the final size 1
	# ---------------------------------------------------------------
	# initialize buffer for Sₘ matrices
	buffer = Vector{Vector{S_matrix{T}}}(undef, length(numbers_of_matrices_at_lvl))
	for i in 1:length(numbers_of_matrices_at_lvl)
		level = Vector{S_matrix{T}}(undef, numbers_of_matrices_at_lvl[i])
		for k in 1:numbers_of_matrices_at_lvl[i]
			level[k] = S_matrix_empty_m_degree(numbers_of_matrices_at_lvl[end-i+1], T)
		end
		buffer[i] = level
	end
	return buffer, numbers_of_matrices_at_lvl, tmp_mat
end

function copy_polynomial!(dst::Polynomial{T}, src::Polynomial{T}) where {T <: AbstractFloat}
	dst.deg = src.deg
	@inbounds copyto!(dst.coeffs, 1, src.coeffs, 1, src.deg + 1)
	return dst
end

function copy_s_matrix!(dst::S_matrix{T}, src::S_matrix{T}) where {T <: AbstractFloat}
	copy_polynomial!(dst.a11, src.a11)
	copy_polynomial!(dst.a12, src.a12)
	copy_polynomial!(dst.a21, src.a21)
	copy_polynomial!(dst.a22, src.a22)
	return dst
end

function initialize_S_matrices!(signal::AbstractVector{Complex{T}}, ϵ::T, buffer::Vector{Vector{S_matrix{T}}}, κ::Integer) where {T <: AbstractFloat}
	M = length(signal)
	for i in 1:M
		# coeffs[3] is for z^2, coeffs[2] if for z^1, coeffs[1] is for z^0
		qₘ = signal[i]
		# AL normalization: 1 / sqrt(1 - κ * ϵ^2 * |q|^2)
		denom_arg = one(T) - T(κ) * (ϵ * ϵ) * T(abs2(qₘ))
		denom_safe = ifelse(denom_arg > eps(T), denom_arg, eps(T))
		matrix_coef = inv(sqrt(denom_safe))
		buffer[1][i].a11.coeffs[3] = matrix_coef * 1.0
		buffer[1][i].a12.coeffs[2] = matrix_coef * ϵ * qₘ
		buffer[1][i].a21.coeffs[2] = matrix_coef * (-κ) * (ϵ * conj(qₘ))
		buffer[1][i].a22.coeffs[1] = matrix_coef * 1.0
	end
end

# Implementation for computing S matrix
# Complexity: O(N log^2 N)
# is used for size of signal vector as a POW OF 2
function compute_S!(signal::AbstractVector{Complex{T}}, buffer::Vector{Vector{S_matrix{T}}},
	numbers_of_matrices_at_lvl::Vector{Int}, tmp_mat::S_matrix{T}) where {T <: AbstractFloat}
	M = length(signal)
	# preallocate memory for fft
	ws = FFTWorkspace(T, 1)
	# multiplication
	for i in 2:length(numbers_of_matrices_at_lvl)
		prev_n = numbers_of_matrices_at_lvl[i-1]
		curr_n = numbers_of_matrices_at_lvl[i]
		for k in 1:curr_n
			left = 2 * k - 1
			right = left + 1
			if right <= prev_n
				SMatrix.matmul!(buffer[i][k], buffer[i-1][right], buffer[i-1][left], tmp_mat, ws)
			else
				# Odd tail at previous level: propagate matrix unchanged.
				copy_s_matrix!(buffer[i][k], buffer[i-1][left])
			end
		end
	end
end

# Chirp Z-Transform algorithm
function czt(coefs::AbstractVector{Complex{T}}, α::Complex{T}, c::Complex{T}, N::Int) where {T <: AbstractFloat}
	M = length(coefs)
	if M == 0 || N <= 0
		return Complex{T}[]
	end

	max_abs_n = max(M - 1, N - 1)
	chirp = Vector{Complex{T}}(undef, max_abs_n + 1)
	chirp[1] = one(Complex{T})
	if max_abs_n > 0
		c_half = sqrt(c)
		c_pow_n = one(Complex{T})
		g = one(Complex{T})
		@inbounds for n in 0:(max_abs_n - 1)
			g *= c_half * c_pow_n
			chirp[n + 2] = g
			c_pow_n *= c
		end
	end

	y = Vector{Complex{T}}(undef, M)
	alpha_inv = inv(α)
	alpha_inv_pow = one(Complex{T})
	@inbounds for n in 0:(M - 1)
		y[n + 1] = coefs[n + 1] * alpha_inv_pow / chirp[n + 1]
		alpha_inv_pow *= alpha_inv
	end

	vlen = M + N - 1
	v = Vector{Complex{T}}(undef, vlen)
	@inbounds for n in (-(M - 1)):(N - 1)
		v[n + M] = chirp[abs(n) + 1]
	end

	# FFT
	L = nextprod([2], M + vlen - 1)
	y_pad = zeros(Complex{T}, L)
	y_pad[1:M] .= y
	v_pad = zeros(Complex{T}, L)
	v_pad[1:vlen] .= v

	fft!(y_pad)
	fft!(v_pad)
	@inbounds for i in 1:L
		y_pad[i] *= v_pad[i]
	end
	ifft!(y_pad)

	result = zeros(Complex{T}, N)
	@inbounds for k in 0:(N - 1)
		result[k + 1] = y_pad[M + k] / chirp[k + 1]
	end
	return result
end

# Implementation of the FNFT using the AL method
# Complexity: O(N log^2 N)
function FNFT_AL_cont(signal::AbstractVector{Complex{T}}, T₁::T, T₂::T, ζ₁::Complex{T}, ζ₂::Complex{T},
	Δζ::Complex{T}, buffer::Vector{Vector{S_matrix{T}}}, numbers_of_matrices_at_lvl::Vector{Int},
	tmp_mat::S_matrix{T}, κ::Integer, hp::Int) where {T <: AbstractFloat}
	N = length(signal)
	ϵ = (T₂ - T₁) / (N - 1)
	# memory is already preallocated
	# BUFFER INITIALIZATION
	initialize_S_matrices!(signal, ϵ, buffer, κ)
	# MULTIPLY MATRICES AND COMPUTE S
	# Sₘ = 1/√(1-κϵ^2|qₘ|^2) * [Z^2      ϵqₘZ]
	#                          [κϵq⁻ₘ *Z    1]
	# S = S₁ * S₂ * ... * Sₙ
	compute_S!(signal, buffer, numbers_of_matrices_at_lvl, tmp_mat)
	S = buffer[end][1]

	# CHIRP-Z ALGORITHM TO COMPUTE b(z) AND a(z)
	# on the grid [ζ₁, ζ₂] with interval Δζ
	# z = exp(im * (ζ₁ + m*Δζ) * ϵ) = exp(im*ζ₁*ϵ) * (exp(im*Δζ*ϵ))^m
	α = exp(im*ζ₁*ϵ)
	c = exp(im*Δζ*ϵ)
	a::Vector{Complex{T}} = czt(S.a11.coeffs[1:(S.a11.deg+1)], α, c, hp)
	b::Vector{Complex{T}} = czt(S.a21.coeffs[1:(S.a21.deg+1)], α, c, hp)

	# denom = zeros(Complex{T}, N + 1)
	# denom[N+1] = 1
	# Z::Vector{Complex{T}} = czt(denom, α, c, hp)
	# a = a ./ Z
	# b = b ./ Z

	# phase move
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

	# TODO: вычисление дискретного спектра (чем быстрее тем лучше)
end

function convention_transform_kappa_minus_one!(ρ::AbstractVector{Complex{T}}) where {T <: AbstractFloat}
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

function compute_fnft_with_refine(signal::AbstractVector{Complex{T}}, T₁::T, T₂::T, ζ₁::Complex{T}, ζ₂::Complex{T}, Δζ::Complex{T}, κ::Integer, refine::Int) where {T <: AbstractFloat}
	M0 = length(signal)
	signal_eff = upsample_signal_linear(signal, refine)
	M = length(signal_eff)
	buffer, numbers_of_matrices_at_lvl, tmp_mat = preallocate_memory(M, T)
	ρ = FNFT_AL_cont(signal_eff, T₁, T₂, ζ₁, ζ₂, Δζ, buffer, numbers_of_matrices_at_lvl, tmp_mat, κ, M0)
	if κ == -1
		convention_transform_kappa_minus_one!(ρ)
	end
	return ρ
end

function compute_FNFT_AL(signal::AbstractVector{Complex{T}}, T₁::T, T₂::T, ζ₁::Complex{T}, ζ₂::Complex{T}, Δζ::Complex{T}, κ::Integer; refine_factor::Int=0, second_order::Bool=false) where {T <: AbstractFloat}
	M0::Int = length(signal)
	refine_coarse = if refine_factor > 0
		refine_factor
	elseif κ == 1
		16
	else
		16
	end
	refine_coarse = max(1, refine_coarse)

	ρ = compute_fnft_with_refine(signal, T₁, T₂, ζ₁, ζ₂, Δζ, κ, refine_coarse)
	if second_order
		refine_fine = 2 * refine_coarse
		ρ_fine = compute_fnft_with_refine(signal, T₁, T₂, ζ₁, ζ₂, Δζ, κ, refine_fine)
		@inbounds for i in eachindex(ρ)
			ρ[i] = 2 * ρ_fine[i] - ρ[i]
		end
	end

	ζ_vals = ζ₁ .+ (0:(M0-1)) .* Δζ
	return ρ, ζ_vals
end

end # module FNFT
