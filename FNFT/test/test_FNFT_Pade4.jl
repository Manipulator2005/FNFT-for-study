include(joinpath(@__DIR__, "..", "src", "FNFT_Pade4.jl"))
using .FNFT_Pade4
using LinearAlgebra
using SpecialFunctions
using Test
using Plots

function rel_l2_finite(ρ_est::AbstractVector, ρ_analytic::AbstractVector)
	mask = isfinite.(ρ_est) .& isfinite.(ρ_analytic)
	sum(mask) == 0 && return NaN
	d = (ρ_est - ρ_analytic)[mask]
	ra = ρ_analytic[mask]
	n = sqrt(sum(abs2, ra))
	n > 0 ? sqrt(sum(abs2, d)) / n : sqrt(sum(abs2, d))
end

"""Обёртка под API `compute_FNFT_Pade4(signal, T₁, T₂, ζ₁, ζ₂, Δζ, κ; h)`. Возвращает `(ρ, ζ_vals)` на той же сетке `ζ`, что и раньше."""
function compute_FNFT_Pade4_on_grid(signal, T₁, T₂, ζ₁, ζ₂, Δζ, κ::Integer; h = nothing)
	Mζ = length(signal)
	ζ_vals = ζ₁ .+ (0:(Mζ - 1)) .* Δζ
	kwargs = h === nothing ? (;) : (; h = h)
	ρ_est = compute_FNFT_Pade4(signal, T₁, T₂, ζ₁, ζ₂, Δζ, Int(κ); kwargs...)
	return ρ_est, ζ_vals
end

h_optimal_fig(T₁, T₂, N) = 15.0  # article (Medvedev 2020) recommends h≈15 for Pade4

@testset "FNFT_Pade4: ρ vs ζ (figures)" begin
	A_sy = 2.7
	λmax_sy = 10.0
	T₁_sy, T₂_sy = -32.0, 32.0
	N_sy = 2^10
	t_sy = range(T₁_sy, T₂_sy, length = N_sy)
	signal_sy = ComplexF64.(A_sy .* sech.(t_sy))
	Δζ_sy = Complex(2λmax_sy / (N_sy - 1))
	ρ_sy, ζ_sy =
		compute_FNFT_Pade4_on_grid(signal_sy, T₁_sy, T₂_sy, Complex(-λmax_sy), Complex(λmax_sy), Δζ_sy, Int32(1); h=h_optimal_fig(T₁_sy, T₂_sy, N_sy))
	ρ_sy_an =
		((λ) ->
			 -(gamma(0.5 - im * λ + A_sy) * gamma(0.5 - im * λ - A_sy)) /
			 (gamma(0.5 - im * λ)^2) * sin(π * A_sy) / cosh(π * λ)).(real.(ζ_sy))
	ζr_sy = real.(ζ_sy)
	p_sy = plot(layout = (3, 1), size = (900, 760))
	plot!(p_sy[1], ζr_sy, real.(ρ_sy), label = "Re ρ (числ.)", linewidth = 1.2)
	plot!(
		p_sy[1],
		ζr_sy,
		real.(ρ_sy_an),
		label = "Re ρ (анал.)",
		linestyle = :dash,
		linewidth = 1.5,
		title = "Satsuma–Yajima: Re ρ(ζ)",
	)
	plot!(p_sy[2], ζr_sy, imag.(ρ_sy), label = "Im ρ (числ.)", linewidth = 1.2)
	plot!(
		p_sy[2],
		ζr_sy,
		imag.(ρ_sy_an),
		label = "Im ρ (анал.)",
		linestyle = :dash,
		linewidth = 1.5,
		title = "Im ρ(ζ)",
	)
	plot!(p_sy[3], ζr_sy, abs.(ρ_sy), label = "|ρ| (числ.)", linewidth = 1.2)
	plot!(
		p_sy[3],
		ζr_sy,
		abs.(ρ_sy_an),
		label = "|ρ| (анал.)",
		linestyle = :dash,
		linewidth = 1.5,
		title = "|ρ|(ζ)",
		xlabel = "ζ",
	)
	path_sy = joinpath(@__DIR__, "rho_vs_zeta_Pade4_SY.png")
	savefig(p_sy, path_sy)
	@test isfile(path_sy)

	A_rect = 2.0 + 0im
	T₁_r, T₂_r = -1.0, 1.0
	λmax_r = 20.0
	N_r = 2^10
	t_r = range(T₁_r, T₂_r, length = N_r)
	q_rect = zeros(ComplexF64, N_r)
	for (i, ti) in enumerate(t_r)
		if T₁_r <= ti <= T₂_r
			q_rect[i] = A_rect
		end
	end
	Δζ_r = Complex(2λmax_r / N_r)
	ρ_r, ζ_r_grid = compute_FNFT_Pade4_on_grid(
		q_rect,
		T₁_r,
		T₂_r,
		Complex(-λmax_r + Δζ_r / 2),
		Complex(λmax_r),
		Δζ_r,
		Int32(1);
		h=h_optimal_fig(T₁_r, T₂_r, N_r),
	)
	ρ_r_an = ((λ) -> begin
		D = sqrt(λ^2 + abs2(A_rect))
		factor = conj(A_rect) / (im * λ) * exp(-2im * λ * T₂_r)
		denom = 1.0 - (D / (im * λ)) * cot(D * (T₂_r - T₁_r))
		factor / denom
	end).(real.(ζ_r_grid))
	ζr_r = real.(ζ_r_grid)
	p_r = plot(layout = (3, 1), size = (900, 760))
	plot!(p_r[1], ζr_r, real.(ρ_r), label = "Re ρ (числ.)", linewidth = 1.2)
	plot!(
		p_r[1],
		ζr_r,
		real.(ρ_r_an),
		label = "Re ρ (анал.)",
		linestyle = :dash,
		linewidth = 1.5,
		title = "Прямоугольный импульс: Re ρ(ζ)",
	)
	plot!(p_r[2], ζr_r, imag.(ρ_r), label = "Im ρ (числ.)", linewidth = 1.2)
	plot!(
		p_r[2],
		ζr_r,
		imag.(ρ_r_an),
		label = "Im ρ (анал.)",
		linestyle = :dash,
		linewidth = 1.5,
		title = "Im ρ(ζ)",
	)
	plot!(p_r[3], ζr_r, abs.(ρ_r), label = "|ρ| (числ.)", linewidth = 1.2)
	plot!(
		p_r[3],
		ζr_r,
		abs.(ρ_r_an),
		label = "|ρ| (анал.)",
		linestyle = :dash,
		linewidth = 1.5,
		title = "|ρ|(ζ)",
		xlabel = "ζ",
	)
	path_r = joinpath(@__DIR__, "rho_vs_zeta_Pade4_rect.png")
	savefig(p_r, path_r)
	@test isfile(path_r)
end

# `h_optimal(T₁,T₂,N) = 15` — статья (Medvedev 2020) рекомендует `h≈15` для Pade4
# (критический максимум `h≈15.57`). С правильной convention `q^(k) = τ^(k+1)·∂_t^k q`
# (см. Schemes_Z.Pade4 docstring) Pade4 достигает почти-машинной точности `~10⁻¹⁰`
# на гладких сигналах при N≥1024.
h_optimal(T₁, T₂, N) = 15.0

# Эмпирические пороги: после исправления τ-конвенции и приведения `h` к статейной
# семантике (`z = τζ`, `h` напрямую в substitution), Pade4 даёт машинную точность
# (~1e-10) на гладких сигналах. На негладких (Ex2, Ex3) точность ограничена
# boundary-эффектами и обусловленностью полинома при больших |q|.

@testset "FNFT_Pade4: Satsuma-Yajima" begin
	A = 2.7
	λmax = 10.0
	T₁, T₂ = -32.0, 32.0
	N = 2^10
	t = range(T₁, T₂, length = N)
	signal = ComplexF64.(A .* sech.(t))
	Δζ = Complex(2λmax / (N - 1))
	ρ_est, ζ_vals = compute_FNFT_Pade4_on_grid(signal, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int32(1); h=h_optimal(T₁, T₂, N))
	ρ_analytic = ((λ) -> -(gamma(0.5 - im * λ + A) * gamma(0.5 - im * λ - A)) / (gamma(0.5 - im * λ)^2) * sin(π * A) / cosh(π * λ)).(real.(ζ_vals))
	# С правильной convention Pade4 даёт ~7e-10 при N=1024 — машинная точность.
	@test rel_l2_finite(ρ_est, ρ_analytic) < 1e-8
end

@testset "FNFT_Pade4: Rectangular pulse" begin
	A = 2.0 + 0im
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
	Δζ = Complex(2λmax / N)
	ρ_est, ζ_vals = compute_FNFT_Pade4_on_grid(q, T₁, T₂, Complex(-λmax + Δζ / 2), Complex(λmax), Δζ, Int32(1); h=h_optimal(T₁, T₂, N))
	ρ_analytic = ((λ) -> begin
		D = sqrt(λ^2 + abs2(A))
		factor = conj(A) / (im * λ) * exp(-2im * λ * T₂)
		denom = 1.0 - (D / (im * λ)) * cot(D * (T₂ - T₁))
		factor / denom
	end).(real.(ζ_vals))
	# Pade ≈ 1e-10 — на 5 порядков лучше FNFT_AL ≈ 9e-5 (constant-q signal: scheme
	# по существу exp(-iτH) от константного H — точно представимо).
	@test rel_l2_finite(ρ_est, ρ_analytic) < 1e-9
end

@testset "FNFT_Pade4: Example 2 (boundary jump)" begin
	α = 1.0 + 0im
	β = -1.0
	γ = sqrt(abs2(α) + β^2)
	λmax = 60.0
	T₁, T₂ = -12.0, 0.0
	N = 2^11
	t = range(T₁, T₂, length = N)
	shift = atanh(β / γ)
	q = zeros(ComplexF64, N)
	for (i, ti) in enumerate(t)
		if ti <= 0
			q[i] = -2im * γ * (α / abs(α)) * sech(2γ * ti + shift)
		end
	end
	Δζ = Complex(2λmax / (N - 1))
	# `q[N] ≈ -1.39i ≠ q[1] ≈ 0` — авто-детект включит fallback `:grid_avg`,
	# который локален и не страдает от Гиббса периодического расширения FFT.
	ρ_est, ζ_vals = compute_FNFT_Pade4_on_grid(q, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int32(1); h=h_optimal(T₁, T₂, N))
	ρ_analytic = ((λ) -> α / (λ - im * β)).(real.(ζ_vals))
	# Pade ≈ 0.23 для этого сигнала ограничено boundary-effect; AL ≈ 6e-4.
	@test rel_l2_finite(ρ_est, ρ_analytic) < 0.3
end

@testset "FNFT_Pade4: Example 3 kappa -1" begin
	G = 1.5
	L = 0.04
	Q = 5.5
	λmax = 250.0
	T₁, T₂ = -1.5, 1.5
	N = 2^12
	t = range(T₁, T₂, length = N)
	signal = ComplexF64.((Q / L) .* (sech.(t ./ L)) .^ (1 .- 2im * G))
	Δζ = Complex(2λmax / (N - 1))
	# С новой convention `h≈15` работает универсально для всех сигналов.
	ρ_est, ζ_vals = compute_FNFT_Pade4_on_grid(signal, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int32(-1); h=h_optimal(T₁, T₂, N))
	ρ_analytic = ((λ) -> begin
		d = 0.5 + im * (λ * L - G)
		f_plus = 0.5 - im * (λ * L + sqrt(G^2 + Q^2))
		f_minus = 0.5 - im * (λ * L - sqrt(G^2 + Q^2))
		g_plus = 1.0 - im * (G + sqrt(G^2 + Q^2))
		g_minus = 1.0 - im * (G - sqrt(G^2 + Q^2))
		-(2.0^(-2im * G)) * Q * gamma(d) * gamma(f_minus) * gamma(f_plus) / (gamma(conj(d)) * gamma(g_minus) * gamma(g_plus))
	end).(real.(ζ_vals))
	# С новой convention Pade4 даёт ~1e-8 для Ex3 при N=4096 (vs AL ~0.005).
	@test rel_l2_finite(ρ_est, ρ_analytic) < 1e-5
end
