module FNFT
using FFTW
using LinearAlgebra
include("../include/Polynomials.jl")
include("../include/S_matrix.jl")
using .Polynomials
using .SMatrix

export compute_FNFT_AL

function preallocate_memory(M::Int32, T::Type{<:AbstractFloat})
    tmp_mat = S_matrix_empty_m_degree(M, T)
    # ---------------------------------------------------------------
    # compute the number of matrices at each level of the multiplication tree
    # example: for M=8, numbers_of_matrices_at_lvl = [8, 4, 2, 1]
    numbers_of_matrices_at_lvl = Vector{Int32}()
    n = M
    while n > 1
        push!(numbers_of_matrices_at_lvl, n)
        n = (n+1) ÷ 2 # integer division with rounding up
    end
    push!(numbers_of_matrices_at_lvl, 1) # add the final size 1
    # ---------------------------------------------------------------
    # initialize buffer for Sₘ matrices
    buffer = Vector{Vector{S_matrix{T}}}(undef, length(numbers_of_matrices_at_lvl) - 1)
    for i in 1:length(numbers_of_matrices_at_lvl)
        level = Vector{S_matrix{T}}(undef, numbers_of_matrices_at_lvl[i])
        for _ in 1:numbers_of_matrices_at_lvl[i]
            push!(level, S_matrix_empty_m_degree(numbers_of_matrices_at_lvl[end - i + 1], T))
        end
        push!(buffer, level)
    end
    return buffer, numbers_of_matrices_at_lvl, tmp_mat
end

function initialize_S_matrices!(signal::AbstractVector{Complex{T}}, ϵ::Float64, buffer::Vector{Vector{S_matrix{T}}}) where {T<:AbstractFloat}
    M = length(signal)
    for i in 1:M
        # coeffs[3] is for z^2, coeffs[2] if for z^1, coeffs[1] is for z^0
        qₘ = signal[i]
        matrix_coef = 1 / sqrt(1 + ϵ^2 * abs2(qₘ))
        buffer[1][i].a11.coeffs[3] = matrix_coef * 1.0
        buffer[1][i].a12.coeffs[2] = matrix_coef * ϵ * qₘ
        buffer[1][i].a21.coeffs[2] = matrix_coef * (-ϵ * conj(qₘ))
        buffer[1][i].a22.coeffs[1] = matrix_coef * 1.0
    end
end

# Implementation for computing S matrix
# Complexity: O(N log^2 N)
# is used for size of signal vector as a pow of 2
function compute_S!(signal::AbstractVector{Complex{T}}, buffer::Vector{Vector{S_matrix{T}}}, numbers_of_matrices_at_lvl::Vector{Int32}, tmp_mat::S_matrix{T}) where {T<:AbstractFloat}
    M = length(signal)
    # multiplication
    for i in 2:length(numbers_of_matrices_at_lvl)
        # set the degree of the temporary polynomial for correct polynomial multiplication
        mat_set_max_degree!(tmp_mat, 2 * numbers_of_matrices_at_lvl[end - i + 2])
        for k in 1:numbers_of_matrices_at_lvl[i - 1] ÷ 2
            S_matrix.matmul!(buffer[i][k], buffer[i - 1][2*k], buffer[i - 1][2*k - 1], tmp_mat)
        end
    end
end

# Chirp Z-Transform algorithm
function czt(coefs::AbstractVector{Complex{T}}, α::Complex{T}, c::Complex{T}, N::Int32) where {T<:AbstractFloat}
    M = length(coefs)
    a_coeffs = [coefs[i] * α^(i-1) for i in 1:M]
    c_vector = [a_coeffs[M+1-i] * c^(-binomial(M+1-i, 2)) for i in 1:M]
    d_vector = [c^(binomial(M-1-i, 2)) for i in 1:M]

    # Perform convolution using FFT
    L = nextprod([2], M + N - 1)
    fft_c_vector = fft(c_vector, L)
    fft_d_vector = fft(d_vector, L)
    fft_product = fft_c_vector .* fft_d_vector
    result = real(ifft(fft_product))

    return [c^(-binomial(i-1, 2)) * result[M+i-1] for i in 1:N]

end

# Implementation of the FNFT using the AL method
# Complexity: O(N log^2 N)
function FNFT_AL_cont(signal::AbstractVector{Complex{T}}, T₁::T, T₂::T, ζ₁::Complex{T}, ζ₂::Complex{T}, 
    Δζ::Complex{T}, buffer::Vector{Vector{S_matrix{T}}}, numbers_of_matrices_at_lvl::Vector{Int32}, 
    tmp_mat::S_matrix{T}, S::S_matrix{T}) where {T<:AbstractFloat}
    
    N = length(signal)
    ϵ = 1 / N
    # memory is already preallocated
    # BUFFER INITIALIZATION
    initialize_S_matrices!(signal, ϵ, buffer)
    # MULTIPLY MATRICES AND COMPUTE S
    # Sₘ = 1/√(1+ϵ^2|qₘ|^2) * [Z^2      ϵqₘZ]
    #                         [-ϵq⁻ₘ *Z    1]
    # S = S₁ * S₂ * ... * Sₙ
    compute_S!(signal, S, buffer, numbers_of_matrices_at_lvl, tmp_mat)

    # CHIRP-Z ALGORITHM TO COMPUTE b(z) AND a(z)
    # on the grid [ζ₁, ζ₂] with interval Δζ
    α = exp(j*ζ₁*ϵ)
    c = exp(j*Δζ*ϵ) # z = α * c^m for m in 0..N-1
    highest_number_of_pow =  (ζ₂-ζ₁) ÷ (N - 1)
    a :: Vector{Coplex{T}} = czt(S.a11, α, c, highest_number_of_pow)
    b :: Vector{Coplex{T}} = czt(S.a12, α, c, highest_number_of_pow)
    denom = Vector{Complex{T}}(undef, N + 1)
    denom[N + 1] = 1
    Z :: Vector{Coplex{T}} = czt(denom, α, c, highest_number_of_pow)
    a = a ./ Z
    b = b ./ Z

    # MULTIPLICATION `a` AND `b`
    # now values of `a` and `b` on the grid are known
    # the only thing left is to multiply them
    multiplier1 = exp(j*ζ*(T₂ + 0.5*ϵ))
    multiplier2 = exp(-j*ζ*(T₁ - 0.5*ϵ))
    a = a .* multiplier1 .* multiplier2
    b = b .* multiplier1 .* multiplier2

    # TODO: Проблема: fft(...) аллоцирует память внутри хот-цикла. ИСПРАВИТЬ!!!
    # TODO: вычисление дискретного спектра (чем быстрее тем лучше)
end

function compute_FNFT_AL(signal::AbstractVector{Complex{T}}, T₁::T, T₂::T, ζ₁::Complex{T}, ζ₂::Complex{T}, Δζ::Complex{T}) where {T<:AbstractFloat}
    M = length(signal)
    # BUFFERS PREALLOCATION
    # there are: matrices in buffer; we use divide and conquer strategy for
    # matrices multiplication, so there are several levels of matrices that we multiply;
    # the numbers of matrices at each level is in the Vector numbers_of_matrices_at_lvl;
    # tmp_mat is for temporary matrix that will be used during matrix multiplication
    # NOTE: see function matmul!(C::S_matrix{T}, A::S_matrix{T}, B::S_matrix{T}, tmp_mat::S_matrix{T})
    # in include/S_matrix.jl
    buffer, numbers_of_matrices_at_lvl, tmp_mat = preallocate_memory(M, T)
    # CALL FNFT_AL_cont
    return FNFT_AL_cont(signal, T₁, T₂, ζ₁, ζ₂, Δζ, buffer, numbers_of_matrices_at_lvl, tmp_mat, S)
end

end # module FNFT