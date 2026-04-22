module FNFT
using FFTW
using LinearAlgebra
using StaticArrays
include("../include/Polynomials.jl")
include("../include/S_matrix.jl")
using .Polynomials
using .SMatrix

export FNFT_AL

# Implementation for computing S matrix
# Complexity: O(N log^2 N)
function compute_S!(signal::AbstractVector{Complex{T}}, ϵ::Float64, S_result::S_matrix{T,N}) where {T<:AbstractFloat, N}
    M = length(signal)

    tmp_poly = PolynomialFixedSize{T,2*M}()
    amounts = []
    n = M
    while n > 1
        push!(amounts, n)
        n = (n+1)÷2
    end
    push!(amounts, 1) # add the final size 1
    buffer = []
    # initialize buffer for Sₘ matrices
    for i in 1:length(amounts) - 1
        level = []
        for _ in 1:amounts[i]
            push!(level, S_matrix{T, 2*(amounts[end - i + 1]) + 1}())
        end
        push!(buffer, level)
    end
    # initialize Sₘ matrices: first M matrices correspond to the original signal, 
    # the rest will be used for intermediate products
    for i in 1:amounts[1] # amounts[1] = M
        qₘ = signal[i]
        matrix_coef = 1 / sqrt(1 + ϵ^2 * abs2(qₘ))
        buffer[1][i].a11.coeffs[3] = matrix_coef * 1.0
        buffer[1][i].a11.deg = 2
        buffer[1][i].a12.coeffs[2] = matrix_coef * ϵ * qₘ
        buffer[1][i].a12.deg = 1
        buffer[1][i].a21.coeffs[2] = matrix_coef * (-ϵ * conj(qₘ))
        buffer[1][i].a21.deg = 1
        buffer[1][i].a22.coeffs[1] = matrix_coef * 1.0
    end

    # multiplication
    for i in 2:length(amounts) - 1
        tmp_poly.deg = 2*(amounts[end - i + 2]) + 1
        for k in 1:amounts[i]
            S_matrix.mul!(buffer[i][k], buffer[i - 1][2 * k], buffer[i - 1][2 * k - 1], tmp_poly)
        end
    end

    # multiplication into S_result
    tmp_poly.deg = 2 * M
    S_matrix.mul!(S_result, buffer[end][end], buffer[end][end - 1], tmp_poly)
    
end


# Implementation of the FNFT using the AL method
# Complexity: O(N log^2 N)
function FNFT_AL(signal::AbstractVector{Complex{T}}, T₁::T, T₂::T, ζ::Complex{T}) where {T<:AbstractFloat}
    N = length(signal)

    # Sₘ = 1/√(1+ϵ^2|qₘ|^2) * [Z^2      ϵqₘZ]
    #                         [-ϵq⁻ₘ *Z    1]
    # S = S₁ * S₂ * ... * Sₙ

    S = S_matrix{T,N}()
    ϵ = 1 / length(signal)
    compute_S!(signal, ϵ, S)

    multiplier1 = exp(j*ζ*(T₂ + 0.5*ϵ))
    multiplier2 = exp(-j*ζ*(T₂ + 0.5*ϵ))
    multiplier3 = exp(-j*ζ*(T₁ - 0.5*ϵ))
    Z = exp(j * ζ * ϵ * M)
    scale!(multiplier1 / Z * multiplier3, S.a11)
    scale!(multiplier1 / Z * multiplier3, S.a12)
    scale!(multiplier2 / Z * multiplier3, S.a21)
    scale!(multiplier2 / Z * multiplier3, S.a22)

    #TODO: быстрое вычисление значения полинома в точке
    #TODO: вычисление дискретного спектра (чем быстрее тем лучше)
end


end # module FNFT
