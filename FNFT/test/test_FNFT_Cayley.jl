include(joinpath(@__DIR__, "..", "src", "FNFT_Cayley.jl"))
using .FNFT_Cayley
using LinearAlgebra
using SpecialFunctions
using Test

# ==============================================================================
# Тесты для FNFT_Cayley — fast O(N log²N) NFT с Cayley-схемой (Medvedev 2020,
# (71)–(74)). Cayley — компактная схема (D=10), но h_critical ≈ 3 (fast variant
# «very inaccurate» при больших h, см. статью). Default h=2.9 — оптимальное:
# гладкие сигналы (SY, Rect) → 1e-7…1e-10; сложные (Ex2, Ex3) асимптотически
# выходят на 1e-6…1e-7 при N ≥ 8k…16k.
# ==============================================================================

function rel_l2_finite(ρ_est::AbstractVector, ρ_analytic::AbstractVector)
	mask = isfinite.(ρ_est) .& isfinite.(ρ_analytic)
	sum(mask) == 0 && return NaN
	d = (ρ_est - ρ_analytic)[mask]
	ra = ρ_analytic[mask]
	n = sqrt(sum(abs2, ra))
	n > 0 ? sqrt(sum(abs2, d)) / n : sqrt(sum(abs2, d))
end

function compute_FNFT_Cayley_on_grid(signal, T₁, T₂, ζ₁, ζ₂, Δζ, κ::Integer; h = nothing)
	Mζ = length(signal)
	ζ_vals = ζ₁ .+ (0:(Mζ - 1)) .* Δζ
	kwargs = h === nothing ? (;) : (; h = h)
	ρ_est = compute_FNFT_Cayley(signal, T₁, T₂, ζ₁, ζ₂, Δζ, Int(κ); kwargs...)
	return ρ_est, ζ_vals
end

# Cayley h_critical ≈ 3.0 (выше — схема разваливается). h=2.9 даёт оптимум.
h_optimal(T₁, T₂, N) = 2.9

@testset "FNFT_Cayley: Satsuma-Yajima" begin
	A = 2.7; λmax = 10.0; T₁, T₂ = -32.0, 32.0; N = 2^10
	t = range(T₁, T₂, length = N)
	signal = ComplexF64.(A .* sech.(t))
	Δζ = Complex(2λmax / (N - 1))
	ρ_est, ζ_vals = compute_FNFT_Cayley_on_grid(signal, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int32(1); h=h_optimal(T₁, T₂, N))
	ρ_analytic = ((λ) -> -(gamma(0.5 - im * λ + A) * gamma(0.5 - im * λ - A)) / (gamma(0.5 - im * λ)^2) * sin(π * A) / cosh(π * λ)).(real.(ζ_vals))
	# h=2.9: гладкий SY → ~1e-6 при N=1024, ~1e-10 при N=8192.
	@test rel_l2_finite(ρ_est, ρ_analytic) < 1e-5
end

@testset "FNFT_Cayley: Rectangular pulse" begin
	A = 2.0 + 0im; T₁, T₂ = -1.0, 1.0; λmax = 20.0; N = 2^10
	q = fill(A, N)
	Δζ = Complex(2λmax / N)
	ρ_est, ζ_vals = compute_FNFT_Cayley_on_grid(q, T₁, T₂, Complex(-λmax + Δζ / 2), Complex(λmax), Δζ, Int32(1); h=h_optimal(T₁, T₂, N))
	ρ_analytic = ((λ) -> begin
		D = sqrt(λ^2 + abs2(A))
		factor = conj(A) / (im * λ) * exp(-2im * λ * T₂)
		denom = 1.0 - (D / (im * λ)) * cot(D * (T₂ - T₁))
		factor / denom
	end).(real.(ζ_vals))
	# Constant-q signal → Cayley точно представляет exp(-iτH(q_const,ζ)) → ~3e-10.
	@test rel_l2_finite(ρ_est, ρ_analytic) < 1e-9
end

@testset "FNFT_Cayley: Example 2 (boundary jump)" begin
	# Cayley на Ex2: pre-asymptotic режим до N≈4096, далее быстрый переход в
	# asymptotic. Используем N=8192 для перехода в режим высокой точности.
	α = 1.0 + 0im; β = -1.0; γ = sqrt(abs2(α) + β^2)
	λmax = 60.0; T₁, T₂ = -12.0, 0.0; N = 2^13
	t = range(T₁, T₂, length = N)
	shift = atanh(β / γ)
	q = zeros(ComplexF64, N)
	for (i, ti) in enumerate(t)
		ti <= 0 && (q[i] = -2im * γ * (α / abs(α)) * sech(2γ * ti + shift))
	end
	Δζ = Complex(2λmax / (N - 1))
	ρ_est, ζ_vals = compute_FNFT_Cayley_on_grid(q, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int32(1); h=h_optimal(T₁, T₂, N))
	ρ_analytic = ((λ) -> α / (λ - im * β)).(real.(ζ_vals))
	# При h=2.9, N=8192 ошибка ≈ 1.8e-4 (asymptotic mode just starting).
	@test rel_l2_finite(ρ_est, ρ_analytic) < 1e-3
end

@testset "FNFT_Cayley: Example 3 kappa -1" begin
	# Cayley на Ex3 (большая амплитуда |q|peak ≈ 137): требует N ≥ 8192 для
	# выхода на asymptotic режим. При N=8192 h=2.9: rel_L2 ≈ 6.4e-3.
	G = 1.5; L = 0.04; Q = 5.5; λmax = 250.0
	T₁, T₂ = -1.5, 1.5; N = 2^13
	t = range(T₁, T₂, length = N)
	signal = ComplexF64.((Q / L) .* (sech.(t ./ L)) .^ (1 .- 2im * G))
	Δζ = Complex(2λmax / (N - 1))
	ρ_est, ζ_vals = compute_FNFT_Cayley_on_grid(signal, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int32(-1); h=h_optimal(T₁, T₂, N))
	ρ_analytic = ((λ) -> begin
		d = 0.5 + im * (λ * L - G)
		f_plus = 0.5 - im * (λ * L + sqrt(G^2 + Q^2))
		f_minus = 0.5 - im * (λ * L - sqrt(G^2 + Q^2))
		g_plus = 1.0 - im * (G + sqrt(G^2 + Q^2))
		g_minus = 1.0 - im * (G - sqrt(G^2 + Q^2))
		-(2.0^(-2im * G)) * Q * gamma(d) * gamma(f_minus) * gamma(f_plus) / (gamma(conj(d)) * gamma(g_minus) * gamma(g_plus))
	end).(real.(ζ_vals))
	@test rel_l2_finite(ρ_est, ρ_analytic) < 1e-2
end
