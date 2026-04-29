# test/test.jl
include("../src/FNFT.jl")
using .FNFT
using Test, SpecialFunctions

# ==============================================================================
# Example 1: Hyperbolic Secant, κ = 1
# ==============================================================================
@testset "Example 1: sech with frequency shift" begin
	q̃ = 5.4
	λ₀ = 3.0
	λmax = 10.0
	T₁, T₂ = -40.0, 40.0
	N = 2^11          # 2048 точек – степень двойки
	t = range(T₁, T₂, length = N)
	q = @. q̃ * exp(-2im * λ₀ * t) * sech(t)
	signal = Vector{ComplexF64}(q)

	Δζ = Complex(2λmax / (N - 1))
	ζ₁ = Complex(-λmax)
	ζ₂ = Complex(λmax)    # не используется, оставлен для ясности

	ρ_est, ζ_vals = FNFT.compute_FNFT_AL(signal, T₁, T₂, ζ₁, ζ₂, Δζ, Int32(1))
	λ_vals = real(ζ_vals)

	function rho_analytic(λ)
		b = -sinpi(1) / cosh(π * (λ - λ₀))
		a = (gamma(0.5 - im*λ)^2) /
			(gamma(0.5 - im*(λ - λ₀) + q̃) * gamma(0.5 - im*(λ - λ₀) - q̃))
		return b / a
	end

	ρ_analytic = rho_analytic.(λ_vals)

	# --- вывод результатов ---
	println("Example 1 (κ=1, sech shift):")
	println("  first 5 λ: ", λ_vals[1:5])
	println("  first 5 ρ_est: ", ρ_est[1:5])
	println("  first 5 ρ_analytic: ", ρ_analytic[1:5])
	println("  max |ρ_est| = ", maximum(abs.(ρ_est)))
	println("  max |ρ_analytic| = ", maximum(abs.(ρ_analytic)))
	# -------------------------

	@test all(isapprox.(ρ_est, 0.0, atol = 1e-10))
end

# ==============================================================================
# Example 2: Rational reflection coefficient (one pole), κ = 1
# ==============================================================================
@testset "Example 2: Rational ρ, discontinuity" begin
	α = 1.0 + 0.0im
	β = -1.0
	γ = sqrt(abs2(α) + β^2)
	λmax = 60.0
	T₁, T₂ = -12.0, 0.0
	N = 2^12          # 4096 точек – степень двойки
	t = range(T₁, T₂, length = N)
	shift = atanh(β / γ)
	q = zeros(ComplexF64, N)
	for (i, ti) in enumerate(t)
		if ti <= 0      # здесь все ti ≤ 0, можно просто присвоить
			q[i] = -2im * γ * (α / abs(α)) * sech(2γ * ti + shift)
		end
	end

	Δζ = Complex(2λmax / (N - 1))
	ζ₁ = Complex(-λmax)
	ζ₂ = Complex(λmax)

	ρ_est, ζ_vals = FNFT.compute_FNFT_AL(q, T₁, T₂, ζ₁, ζ₂, Δζ, Int32(1))
	λ_vals = real(ζ_vals)

	rho_analytic(λ) = α / (λ - im*β)
	ρ_analytic = rho_analytic.(λ_vals)

	# --- вывод результатов ---
	println("Example 2 (κ=1, rational pole):")
	println("  first 5 λ: ", λ_vals[1:5])
	println("  first 5 ρ_est: ", ρ_est[1:5])
	println("  first 5 ρ_analytic: ", ρ_analytic[1:5])
	err = maximum(abs.(ρ_est - ρ_analytic))
	println("  max |ρ_est - ρ_analytic| = ", err)
	# -------------------------

	@test all(isapprox.(ρ_est, ρ_analytic, rtol = 1e-3))
end

# ==============================================================================
# Example 3: Hyperbolic Secant, κ = -1
# ==============================================================================
@testset "Example 3: sech^{1-2iG}" begin
	G = 1.5
	L = 0.04
	Q = 5.5
	λmax = 250.0
	T₁, T₂ = -1.5, 1.5
	N = 2^12          # 4096 точек – степень двойки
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

	# --- вывод результатов ---
	println("Example 3 (κ=-1, sech power):")
	println("  first 5 λ: ", λ_vals[1:5])
	println("  first 5 ρ_est: ", ρ_est[1:5])
	println("  first 5 ρ_analytic: ", ρ_analytic[1:5])
	err = maximum(abs.(ρ_est - ρ_analytic))
	println("  max |ρ_est - ρ_analytic| = ", err)
	# -------------------------

	@test all(isapprox.(ρ_est, ρ_analytic, rtol = 1e-2))
end

