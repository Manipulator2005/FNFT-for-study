include("../src/FNFT.jl")
using .FNFT
using Test, SpecialFunctions

"""Relative discrete ℓ² error, ignoring indices where either vector is non-finite (e.g. analytic poles at λ = 0)."""
function rel_l2_finite(ρ_est::AbstractVector, ρ_analytic::AbstractVector)
	mask = isfinite.(ρ_est) .& isfinite.(ρ_analytic)
	sum(mask) == 0 && return NaN
	d = (ρ_est - ρ_analytic)[mask]
	ra = ρ_analytic[mask]
	n = sqrt(sum(abs2, ra))
	n > 0 ? sqrt(sum(abs2, d)) / n : sqrt(sum(abs2, d))
end

# --- Runners for each example (shared by @testset and L2-vs-N plots) ---

function run_satsuma_yajima(; N::Int)
	A = 2.7
	λmax = 10.0
	T₁, T₂ = -32.0, 32.0
	t = range(T₁, T₂, length = N)
	q = @. A * sech(t)
	signal = Vector{ComplexF64}(q)
	Δζ = Complex(2λmax / (N - 1))
	ζ₁ = Complex(-λmax)
	ζ₂ = Complex(λmax)
	ρ_est, ζ_vals = FNFT.compute_FNFT_AL(signal, T₁, T₂, ζ₁, ζ₂, Δζ, Int32(1))
	λ_vals = real(ζ_vals)
	function rho_analytic(λ)
		return - (gamma(0.5 - im*λ + A) * gamma(0.5 - im*λ - A)) /
				 (gamma(0.5 - im*λ)^2) * sin(π*A) / cosh(π*λ)
	end
	ρ_analytic = rho_analytic.(λ_vals)
	diff = ρ_est - ρ_analytic
	norm_analytic = sqrt(sum(abs2, ρ_analytic))
	rel_err = norm_analytic > 0 ? sqrt(sum(abs2, diff))/norm_analytic : sqrt(sum(abs2, diff))
	return rel_err, ρ_est, ρ_analytic
end

function run_rectangular_pulse(; N::Int)
	A = 2.0 + 0.0im
	T₁, T₂ = -1.0, 1.0
	λmax = 20.0
	t = range(T₁, T₂, length = N)
	q = zeros(ComplexF64, N)
	for (i, ti) in enumerate(t)
		if T₁ <= ti <= T₂
			q[i] = A
		end
	end
	Δζ = Complex(2λmax / N)
	ζ₁ = Complex(-λmax + Δζ/2)
	ζ₂ = Complex(λmax)
	ρ_est, ζ_vals = FNFT.compute_FNFT_AL(q, T₁, T₂, ζ₁, ζ₂, Δζ, Int32(1))
	λ_vals = real(ζ_vals)
	function rho_analytic(λ)
		D = sqrt(λ^2 + abs2(A))
		factor = conj(A) / (im*λ) * exp(-2im*λ*T₂)
		denom = 1.0 - (D / (im*λ)) * cot(D*(T₂ - T₁))
		return factor / denom
	end
	ρ_analytic = rho_analytic.(λ_vals)
	rel_err = rel_l2_finite(ρ_est, ρ_analytic)
	return rel_err, ρ_est, ρ_analytic
end

function run_example2_rational_rho(; N::Int)
	α = 1.0 + 0.0im
	β = -1.0
	γ = sqrt(abs2(α) + β^2)
	λmax = 60.0
	T₁, T₂ = -12.0, 0.0
	t = range(T₁, T₂, length = N)
	shift = atanh(β / γ)
	q = zeros(ComplexF64, N)
	for (i, ti) in enumerate(t)
		if ti <= 0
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
	diff = ρ_est - ρ_analytic
	norm_analytic = sqrt(sum(abs2, ρ_analytic))
	rel_err = sqrt(sum(abs2, diff)) / norm_analytic
	return rel_err, ρ_est, ρ_analytic
end

function run_example3_sech_complex(; N::Int)
	G = 1.5
	L = 0.04
	Q = 5.5
	λmax = 250.0
	T₁, T₂ = -1.5, 1.5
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
	diff = ρ_est - ρ_analytic
	norm_analytic = sqrt(sum(abs2, ρ_analytic))
	rel_err = sqrt(sum(abs2, diff)) / norm_analytic
	return rel_err, ρ_est, ρ_analytic
end

# ==============================================================================
# Test: Satsuma-Yajima function (sech, A = 2.7)
# Analytic continuous spectrum from [16]:
#   q̂(λ) = - Γ(½ - jλ + A) Γ(½ - jλ - A) / Γ²(½ - jλ) * sin(πA) / cosh(πλ)
# ==============================================================================
@testset "Satsuma-Yajima (A=2.7)" begin
	println()
	N = 2^10
	rel_err, ρ_est, ρ_analytic = run_satsuma_yajima(; N = N)
	diff = ρ_est - ρ_analytic
	println("Satsuma-Yajima: relative L2 error = $rel_err")
	println("Max |ρ_est - ρ_analytic| = $(maximum(abs.(diff)))")
	println("Sample ρ_est[1:5] = ", ρ_est[1:5])
	println("Sample ρ_analytic[1:5] = ", ρ_analytic[1:5])
end

# ==============================================================================
# Test: Rectangular pulse
#   q(t) = A   for t ∈ [T₁, T₂], 0 otherwise.
# Analytic continuous spectrum from [1]:
#   q̂(λ) = (A*)/(jλ) e^{-2jλ T₂} ( 1 - (D/(jλ)) cot(D(T₂ - T₁)) )^{-1},
#   where D = √(λ² + |A|²).
# ==============================================================================
@testset "Rectangular pulse (A=2, T₁=-1, T₂=1)" begin
	println()
	N = 2^10
	rel_err, ρ_est, ρ_analytic = run_rectangular_pulse(; N = N)
	diff = ρ_est - ρ_analytic
	mask_f = isfinite.(ρ_est) .& isfinite.(ρ_analytic)
	mx = sum(mask_f) > 0 ? maximum(abs.(diff[mask_f])) : NaN
	println("Rectangular pulse: relative L2 error = $rel_err (finite λ nodes only)")
	println("Max |ρ_est - ρ_analytic| = $mx")
	println("Sample ρ_est[1:5] = ", ρ_est[1:5])
	println("Sample ρ_analytic[1:5] = ", ρ_analytic[1:5])
end

# ==============================================================================
# Example 2: Rational reflection coefficient (one pole), κ = 1
#   Analytic: ρ(λ) = α / (λ - iβ)
# ==============================================================================
@testset "Example 2: Rational ρ, discontinuity" begin
	println()
	N = 2^11
	rel_err, ρ_est, ρ_analytic = run_example2_rational_rho(; N = N)
	diff = ρ_est - ρ_analytic
	println("Example 2: relative L2 error = $rel_err")
	println("Max |ρ_est - ρ_analytic| = $(maximum(abs.(diff)))")
	println("Sample ρ_est[1:5] = ", ρ_est[1:5])
	println("Sample ρ_analytic[1:5] = ", ρ_analytic[1:5])
	# @test all(isapprox.(ρ_est, ρ_analytic, rtol=1e-3))
end

# ==============================================================================
# Example 3: Hyperbolic Secant, κ = -1
#   q(t) = (Q/L) * sech(t/L)^{1-2iG}
# ==============================================================================
@testset "Example 3: sech^{1-2iG}" begin
	println()
	N = 2^12
	rel_err, ρ_est, ρ_analytic = run_example3_sech_complex(; N = N)
	diff = ρ_est - ρ_analytic
	println("Example 3: relative L2 error = $rel_err")
	println("Max |ρ_est - ρ_analytic| = $(maximum(abs.(diff)))")
	println("Sample ρ_est[1:5] = ", ρ_est[1:5])
	println("Sample ρ_analytic[1:5] = ", ρ_analytic[1:5])
	#@test all(isapprox.(ρ_est, ρ_analytic, rtol=1e-2))
end

# ==============================================================================
# L2 error vs number of samples N (logarithmic axes; N = 2^k, k = 8,…,16)
# ==============================================================================
using Plots

let
	ENV["GKSwstype"] = "100"
	Ns = 2 .^ (8:16)
	err_sy = Float64[]
	err_rect = Float64[]
	err_ex2 = Float64[]
	err_ex3 = Float64[]
	for N in Ns
		push!(err_sy, run_satsuma_yajima(; N = N)[1])
		push!(err_rect, run_rectangular_pulse(; N = N)[1])
		push!(err_ex2, run_example2_rational_rho(; N = N)[1])
		push!(err_ex3, run_example3_sech_complex(; N = N)[1])
	end
	mask_finite(v) = isfinite.(v) .& (v .> 0)

	log_axes = (; xscale = :log2, yscale = :log10, minorgrid = true)

	p1 = plot(Ns[mask_finite(err_sy)], err_sy[mask_finite(err_sy)];
		marker = :circle, log_axes...,
		xlabel = "N (log₂)", ylabel = "error (log₁₀)",
		title = "Satsuma–Yajima (κ = 1)", legend = false)

	p2 = plot(Ns[mask_finite(err_rect)], err_rect[mask_finite(err_rect)];
		marker = :circle, log_axes...,
		xlabel = "N (log₂)", ylabel = "error (log₁₀)",
		title = "Rectangular pulse (κ = 1)", legend = false)

	p3 = plot(Ns[mask_finite(err_ex2)], err_ex2[mask_finite(err_ex2)];
		marker = :circle, log_axes...,
		xlabel = "N (log₂)", ylabel = "error (log₁₀)",
		title = "Example 2: rational ρ", legend = false)

	p4 = plot(Ns[mask_finite(err_ex3)], err_ex3[mask_finite(err_ex3)];
		marker = :circle, log_axes...,
		xlabel = "N (log₂)", ylabel = "error (log₁₀)",
		title = "Example 3: sech^{1-2iG} (κ = -1)", legend = false)

	combined = plot(p1, p2, p3, p4; layout = (4, 1), size = (520, 1120))
	out_png = joinpath(@__DIR__, "L2_error_vs_N.png")
	savefig(combined, out_png)
	println()
	println("Saved L2-vs-N figure to ", out_png)
end
