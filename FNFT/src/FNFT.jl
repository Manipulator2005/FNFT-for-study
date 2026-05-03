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

function initialize_S_matrices!(signal::AbstractVector{Complex{T}}, ϵ::T, buffer::Vector{Vector{S_matrix{T}}}, κ::Integer) where {T <: AbstractFloat}
	M = length(signal)
	for i in 1:M
		# coeffs[3] is for z^2, coeffs[2] if for z^1, coeffs[1] is for z^0
		qₘ = signal[i]
		# AL normalization: 1 / sqrt(1 + κ * ϵ^2 * |q|^2)
		matrix_coef = one(T) + T(κ) * (ϵ * ϵ) * T(abs2(qₘ))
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
	# preallocate memory for fft, we use 1 here and it will increased
	# see function ensure_workspace_length! in module FFT_setup
	ws = FFTWorkspace(T, 1)
	# multiplication
	for i in 2:length(numbers_of_matrices_at_lvl)
		curr_n = numbers_of_matrices_at_lvl[i]
		for k in 1:curr_n
			left = 2 * k - 1
			right = left + 1
				SMatrix.matmul!(buffer[i][k], buffer[i-1][right], buffer[i-1][left], tmp_mat, ws)
		end
	end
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

	# CHIRP Z-TRANSFORM ALGORITHM TO COMPUTE b(z) AND a(z)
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

function compute_FNFT_AL(signal::AbstractVector{Complex{T}}, T₁::T, T₂::T, ζ₁::Complex{T}, ζ₂::Complex{T}, Δζ::Complex{T}, κ::Integer) where {T <: AbstractFloat}
	M0::Int = length(signal)
	buffer, numbers_of_matrices_at_lvl, tmp_mat = preallocate_memory(M0, T)
	ρ = FNFT_AL_cont(signal, T₁, T₂, ζ₁, ζ₂, Δζ, buffer, numbers_of_matrices_at_lvl, tmp_mat, κ, M0)
	if κ == -1
		convention_transform_kappa_minus_one!(ρ)
	end
	ζ_vals = ζ₁ .+ (0:(M0-1)) .* Δζ
	return ρ, ζ_vals
end

end # module FNFT
