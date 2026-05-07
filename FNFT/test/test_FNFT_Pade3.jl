include(joinpath(@__DIR__, "..", "src", "FNFT_Pade3.jl"))
using .FNFT_Pade3
using LinearAlgebra
using SpecialFunctions
using Test

# ==============================================================================
# Тесты для FNFT_Pade3 — fast O(N log²N) NFT с Padé n=3 аппроксимацией.
# Структурно идентично `test_FNFT_Pade4.jl`. Pade3 имеет меньшую степень
# полинома листа (D=18) → лучше Float64-обусловленность, при тех же безразмерных
# производных q⁽¹⁾..q⁽⁴⁾. Теоретическая сходимость `O(τ⁴)` (4-го порядка).
# ==============================================================================

function rel_l2_finite(ρ_est::AbstractVector, ρ_analytic::AbstractVector)
	mask = isfinite.(ρ_est) .& isfinite.(ρ_analytic)
	sum(mask) == 0 && return NaN
	d = (ρ_est - ρ_analytic)[mask]
	ra = ρ_analytic[mask]
	n = sqrt(sum(abs2, ra))
	n > 0 ? sqrt(sum(abs2, d)) / n : sqrt(sum(abs2, d))
end

function compute_FNFT_Pade3_on_grid(signal, T₁, T₂, ζ₁, ζ₂, Δζ, κ::Integer; h = nothing)
	Mζ = length(signal)
	ζ_vals = ζ₁ .+ (0:(Mζ - 1)) .* Δζ
	kwargs = h === nothing ? (;) : (; h = h)
	ρ_est = compute_FNFT_Pade3(signal, T₁, T₂, ζ₁, ζ₂, Δζ, Int(κ); kwargs...)
	return ρ_est, ζ_vals
end

# Статья (Medvedev 2020): h≈11 для Pade3 (критический максимум h≈11.65).
h_optimal(T₁, T₂, N) = 11.0

@testset "FNFT_Pade3: Satsuma-Yajima" begin
	A = 2.7; λmax = 10.0; T₁, T₂ = -32.0, 32.0; N = 2^10
	t = range(T₁, T₂, length = N)
	signal = ComplexF64.(A .* sech.(t))
	Δζ = Complex(2λmax / (N - 1))
	ρ_est, ζ_vals = compute_FNFT_Pade3_on_grid(signal, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int32(1); h=h_optimal(T₁, T₂, N))
	ρ_analytic = ((λ) -> -(gamma(0.5 - im * λ + A) * gamma(0.5 - im * λ - A)) / (gamma(0.5 - im * λ)^2) * sin(π * A) / cosh(π * λ)).(real.(ζ_vals))
	# С правильной convention Pade3 даёт ~1e-9 при N=1024 — машинная точность.
	@test rel_l2_finite(ρ_est, ρ_analytic) < 1e-7
end

@testset "FNFT_Pade3: Rectangular pulse" begin
	A = 2.0 + 0im; T₁, T₂ = -1.0, 1.0; λmax = 20.0; N = 2^10
	q = fill(A, N)
	Δζ = Complex(2λmax / N)
	ρ_est, ζ_vals = compute_FNFT_Pade3_on_grid(q, T₁, T₂, Complex(-λmax + Δζ / 2), Complex(λmax), Δζ, Int32(1); h=h_optimal(T₁, T₂, N))
	ρ_analytic = ((λ) -> begin
		D = sqrt(λ^2 + abs2(A))
		factor = conj(A) / (im * λ) * exp(-2im * λ * T₂)
		denom = 1.0 - (D / (im * λ)) * cot(D * (T₂ - T₁))
		factor / denom
	end).(real.(ζ_vals))
	# Constant-q signal — Pade3 точно представляет exp(-iτH(q_const,ζ)) → 1e-10.
	@test rel_l2_finite(ρ_est, ρ_analytic) < 1e-9
end

@testset "FNFT_Pade3: Example 2 (boundary jump)" begin
	α = 1.0 + 0im; β = -1.0; γ = sqrt(abs2(α) + β^2)
	λmax = 60.0; T₁, T₂ = -12.0, 0.0; N = 2^11
	t = range(T₁, T₂, length = N)
	shift = atanh(β / γ)
	q = zeros(ComplexF64, N)
	for (i, ti) in enumerate(t)
		ti <= 0 && (q[i] = -2im * γ * (α / abs(α)) * sech(2γ * ti + shift))
	end
	Δζ = Complex(2λmax / (N - 1))
	ρ_est, ζ_vals = compute_FNFT_Pade3_on_grid(q, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int32(1); h=h_optimal(T₁, T₂, N))
	ρ_analytic = ((λ) -> α / (λ - im * β)).(real.(ζ_vals))
	# boundary jump → Гиббс / fallback :grid_avg O(τ²) → плато ~0.28.
	@test rel_l2_finite(ρ_est, ρ_analytic) < 0.3
end

@testset "FNFT_Pade3: Example 3 kappa -1" begin
	G = 1.5; L = 0.04; Q = 5.5; λmax = 250.0
	T₁, T₂ = -1.5, 1.5; N = 2^12
	t = range(T₁, T₂, length = N)
	signal = ComplexF64.((Q / L) .* (sech.(t ./ L)) .^ (1 .- 2im * G))
	Δζ = Complex(2λmax / (N - 1))
	ρ_est, ζ_vals = compute_FNFT_Pade3_on_grid(signal, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int32(-1); h=h_optimal(T₁, T₂, N))
	ρ_analytic = ((λ) -> begin
		d = 0.5 + im * (λ * L - G)
		f_plus = 0.5 - im * (λ * L + sqrt(G^2 + Q^2))
		f_minus = 0.5 - im * (λ * L - sqrt(G^2 + Q^2))
		g_plus = 1.0 - im * (G + sqrt(G^2 + Q^2))
		g_minus = 1.0 - im * (G - sqrt(G^2 + Q^2))
		-(2.0^(-2im * G)) * Q * gamma(d) * gamma(f_minus) * gamma(f_plus) / (gamma(conj(d)) * gamma(g_minus) * gamma(g_plus))
	end).(real.(ζ_vals))
	# С новой convention Pade3 даёт ~1e-7 для Ex3 при N=4096.
	@test rel_l2_finite(ρ_est, ρ_analytic) < 1e-4
end
