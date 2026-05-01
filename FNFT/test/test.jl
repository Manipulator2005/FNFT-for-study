include("../src/FNFT.jl")
using .FNFT
using Test, SpecialFunctions, Plots

# ==============================================================================
# Test: Satsuma-Yajima function (sech, A = 2.7)
# Analytic continuous spectrum from [16]:
#   q̂(λ) = - Γ(½ - jλ + A) Γ(½ - jλ - A) / Γ²(½ - jλ) * sin(πA) / cosh(πλ)
# ==============================================================================
@testset "Satsuma-Yajima (A=2.7)" begin
    A = 2.7
    λmax = 10.0
    T₁, T₂ = -32.0, 32.0
    N = 2^10          # 1024 points
    t = range(T₁, T₂, length = N)
    q = @. A * sech(t)
    signal = Vector{ComplexF64}(q)

    Δζ = Complex(2λmax / (N - 1))
    ζ₁ = Complex(-λmax)
    ζ₂ = Complex(λmax)

    ρ_est, ζ_vals = FNFT.compute_FNFT_AL(signal, T₁, T₂, ζ₁, ζ₂, Δζ, Int32(1))
    λ_vals = real(ζ_vals)

    # Analytic formula as given in the prompt
    function rho_analytic(λ)
        return - (gamma(0.5 - im*λ + A) * gamma(0.5 - im*λ - A)) /
                 (gamma(0.5 - im*λ)^2) * sin(π*A) / cosh(π*λ)
    end
    ρ_analytic = rho_analytic.(λ_vals)

    err = maximum(abs.(ρ_est - ρ_analytic))
    println("Satsuma-Yajima: max |ρ_est - ρ_analytic| = $err")
    println("Sample ρ_est[1:5] = ", ρ_est[1:5])
    println("Sample ρ_analytic[1:5] = ", ρ_analytic[1:5])

    p = plot(λ_vals, abs.(ρ_est), label="|ρ_est|")
    plot!(p, λ_vals, abs.(ρ_analytic), label="|ρ_analytic|", linestyle=:dash)
    savefig(p, "satsuma_yajima.png")

end

# ==============================================================================
# Test: Rectangular pulse
#   q(t) = A   for t ∈ [T₁, T₂], 0 otherwise.
# Analytic continuous spectrum from [1]:
#   q̂(λ) = (A*)/(jλ) e^{-2jλ T₂} ( 1 - (D/(jλ)) cot(D(T₂ - T₁)) )^{-1},
#   where D = √(λ² + |A|²).
# ==============================================================================
@testset "Rectangular pulse (A=2, T₁=-1, T₂=1)" begin
    A = 2.0 + 0.0im   # amplitude (real here, but formula uses A*)
    T₁, T₂ = -1.0, 1.0
    λmax = 20.0
    N = 2^10
    t = range(T₁, T₂, length = N)
    q = zeros(ComplexF64, N)
    for (i, ti) in enumerate(t)
        if T₁ <= ti <= T₂
            q[i] = A
        end
    end
    signal = q

    # Shift grid by half‑step to avoid λ = 0
    Δζ = Complex(2λmax / N)
    ζ₁ = Complex(-λmax + Δζ/2)
    ζ₂ = Complex(λmax)

    ρ_est, ζ_vals = FNFT.compute_FNFT_AL(signal, T₁, T₂, ζ₁, ζ₂, Δζ, Int32(1))
    λ_vals = real(ζ_vals)

    # Formula exactly as in the prompt
    function rho_analytic(λ)
        D = sqrt(λ^2 + abs2(A))
        factor = conj(A) / (im*λ) * exp(-2im*λ*T₂)
        denom = 1.0 - (D / (im*λ)) * cot(D*(T₂ - T₁))
        return factor / denom
    end
    ρ_analytic = rho_analytic.(λ_vals)

    err = maximum(abs.(ρ_est - ρ_analytic))
    println("Rectangular pulse: max |ρ_est - ρ_analytic| = $err")
    println("Sample ρ_est[1:5] = ", ρ_est[1:5])
    println("Sample ρ_analytic[1:5] = ", ρ_analytic[1:5])

    p = plot(λ_vals, real(ρ_est), label="Re(ρ_est)")
    plot!(p, λ_vals, real(ρ_analytic), label="Re(ρ_analytic)", linestyle=:dash)
    savefig(p, "rectangular_pulse.png")

end

# # ==============================================================================
# # Example 1: Hyperbolic Secant with frequency shift, κ = 1
# #   Analytic ρ(λ) is identically zero for the given parameters.
# # ==============================================================================
# @testset "Example 1: sech with frequency shift" begin
#     q̃ = 5.4
#     λ₀ = 3.0
#     λmax = 10.0
#     T₁, T₂ = -32.0, 32.0
#     N = 2^11          # 2048 points
#     t = range(T₁, T₂, length = N)
#     q = @. q̃ * exp(-2im * λ₀ * t) * sech(t)
#     signal = Vector{ComplexF64}(q)

#     Δζ = Complex(2λmax / (N - 1))
#     ζ₁ = Complex(-λmax)
#     ζ₂ = Complex(λmax)

#     ρ_est, ζ_vals = FNFT.compute_FNFT_AL(signal, T₁, T₂, ζ₁, ζ₂, Δζ, Int32(1))
#     λ_vals = real(ζ_vals)

#     # Analytic reflection coefficient is zero for this particular choice
#     function rho_analytic(λ)
#         b = -sinpi(1) / cosh(π * (λ - λ₀))
#         a = (gamma(0.5 - im*λ)^2) /
#             (gamma(0.5 - im*(λ - λ₀) + q̃) * gamma(0.5 - im*(λ - λ₀) - q̃))
#         return b / a
#     end
#     ρ_analytic = rho_analytic.(λ_vals)

#     err = maximum(abs.(ρ_est - ρ_analytic))
#     println("Example 1: max |ρ_est - ρ_analytic| = $err")
#     println("Max |ρ_est| = ", maximum(abs.(ρ_est)))
#     println("Sample ρ_est[1:5] = ", ρ_est[1:5])

#     p = plot(λ_vals, abs.(ρ_est), label="|ρ_est|", yscale=:log10,
#              title="sech with frequency shift (analytic ρ ≡ 0)")
#     hline!([1e-12], label="atol=1e-12", linestyle=:dash, color=:black)
#     savefig(p, "sech_freq_shift.png")

#     @test all(isapprox.(ρ_est, 0.0, atol=1e-12))
# end

# # ==============================================================================
# # Example 2: Rational reflection coefficient (one pole), κ = 1
# #   Analytic: ρ(λ) = α / (λ - iβ)
# # ==============================================================================
# @testset "Example 2: Rational ρ, discontinuity" begin
#     α = 1.0 + 0.0im
#     β = -1.0
#     γ = sqrt(abs2(α) + β^2)
#     λmax = 60.0
#     T₁, T₂ = -12.0, 0.0
#     N = 2^12          # 4096 points
#     t = range(T₁, T₂, length = N)
#     shift = atanh(β / γ)
#     q = zeros(ComplexF64, N)
#     for (i, ti) in enumerate(t)
#         if ti <= 0
#             q[i] = -2im * γ * (α / abs(α)) * sech(2γ * ti + shift)
#         end
#     end

#     Δζ = Complex(2λmax / (N - 1))
#     ζ₁ = Complex(-λmax)
#     ζ₂ = Complex(λmax)

#     ρ_est, ζ_vals = FNFT.compute_FNFT_AL(q, T₁, T₂, ζ₁, ζ₂, Δζ, Int32(1))
#     λ_vals = real(ζ_vals)

#     rho_analytic(λ) = α / (λ - im*β)
#     ρ_analytic = rho_analytic.(λ_vals)

#     err = maximum(abs.(ρ_est - ρ_analytic))
#     println("Example 2: max |ρ_est - ρ_analytic| = $err")
#     println("Sample ρ_est[1:5] = ", ρ_est[1:5])
#     println("Sample ρ_analytic[1:5] = ", ρ_analytic[1:5])

#     p = plot(λ_vals, real(ρ_est), label="Re(ρ_est)")
#     plot!(p, λ_vals, real(ρ_analytic), label="Re(ρ_analytic)", linestyle=:dash)
#     savefig(p, "rational_rho.png")

#     @test all(isapprox.(ρ_est, ρ_analytic, rtol=1e-3))
# end

# ==============================================================================
# Example 3: Hyperbolic Secant, κ = -1
#   q(t) = (Q/L) * sech(t/L)^{1-2iG}
# ==============================================================================
@testset "Example 3: sech^{1-2iG}" begin
    G = 1.5
    L = 0.04
    Q = 5.5
    λmax = 250.0
    T₁, T₂ = -1.5, 1.5
    N = 2^12          # 4096 points
    t = range(T₁, T₂, length = N)
    q = @. (Q / L) * (sech(t / L))^(1 - 2im*G)
    signal = Vector{ComplexF64}(q)

    Δζ = Complex(2λmax / (N - 1))
    ζ₁ = Complex(-λmax)
    ζ₂ = Complex(λmax)

    ρ_est, ζ_vals = FNFT.compute_FNFT_AL(signal, T₁, T₂, ζ₁, ζ₂, Δζ, Int32(-1))
    λ_vals = real(ζ_vals)

    function rho_analytic(λ)
        d       = 0.5 + im * (λ * L - G)
        f_plus  = 0.5 - im * (λ * L + sqrt(G^2 + Q^2))
        f_minus = 0.5 - im * (λ * L - sqrt(G^2 + Q^2))
        g_plus  = 1.0 - im * (G + sqrt(G^2 + Q^2))
        g_minus = 1.0 - im * (G - sqrt(G^2 + Q^2))
        return -2.0^(-2im * G) * Q * gamma(d) * gamma(f_minus) * gamma(f_plus) /
               (gamma(conj(d)) * gamma(g_minus) * gamma(g_plus))
    end

    ρ_analytic = rho_analytic.(λ_vals)

    err = maximum(abs.(ρ_est - ρ_analytic))
    println("Example 3: max |ρ_est - ρ_analytic| = $err")
    println("Sample ρ_est[1:5] = ", ρ_est[1:5])
    println("Sample ρ_analytic[1:5] = ", ρ_analytic[1:5])

    p = plot(λ_vals, abs.(ρ_est), label="|ρ_est|")
    plot!(p, λ_vals, abs.(ρ_analytic), label="|ρ_analytic|", linestyle=:dash)
    savefig(p, "sech_power.png")

end