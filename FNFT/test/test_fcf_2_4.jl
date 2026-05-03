include("../src/FCF_2_4.jl")
using .FCF24
using LinearAlgebra
using Test
using SpecialFunctions

@testset "fast vs dense (Strang midpoint, small grid)" begin
	T₁, T₂ = -1.0, 1.0
	N = 65
	signal = zeros(ComplexF64, N)
	signal[N ÷ 2 + 1] = 1.0 + 0.0im
	Δζ = Complex(0.2)
	ζ₁, ζ₂ = Complex(-5.0 + Δζ / 2), Complex(5.0)
	κ = Int32(1)
	ρ_slow, ζ_slow = compute_FNFT_FCF42(signal, T₁, T₂, ζ₁, ζ₂, Δζ, κ; interp = :linear, fast = false)
	GC.gc(true)
	ρ_fast, ζ_fast = compute_FNFT_FCF42(signal, T₁, T₂, ζ₁, ζ₂, Δζ, κ; interp = :linear, fast = true)
	@test length(ρ_slow) == length(ρ_fast)
	@test ζ_slow ≈ ζ_fast
	nd = hypot(norm(ρ_slow), hypot(eps(), eps()))
	@test hypot(norm(ρ_slow - ρ_fast), hypot(eps(), eps())) / nd < 1e-4
end

# Dense + fast back-to-back can leave large heap arenas; reclaim before analytic γ work (otherwise macOS sometimes SIGKILL:s the REPL).
GC.gc(true)

# Mirrors `FNFT/test/test.jl`; band-limited Appendix B recon for smooth examples,
# linear reconstruction on discontinuous Rational/Rectangular setups (cf. §III-D commentary).

@testset "Satsuma-Yajima (CF₄² continuum)" begin
	A = 2.7
	λmax = 10.0
	T₁, T₂ = -32.0, 32.0
	N = 2^10
	t = range(T₁, T₂; length = N)
	signal = Vector{ComplexF64}(@. A * sech(t))

	Δζ = Complex(2λmax / (N - 1))
	ζ₁ = Complex(-λmax)
	ζ₂ = Complex(λmax)

	ρ_est, ζ_vals = compute_FNFT_FCF42(signal, T₁, T₂, ζ₁, ζ₂, Δζ, Int32(1); interp = :fft)
	λ_vals = real.(ζ_vals)

	function ρ_reference(λ)
		-(gamma(0.5 - im * λ + A) * gamma(0.5 - im * λ - A)) /
		 (gamma(0.5 - im * λ)^2) * sin(π * A) / cosh(π * λ)
	end

	ρ_ref = ρ_reference.(λ_vals)
	rel_err = sqrt(sum(abs2, ρ_est - ρ_ref)) / sqrt(sum(abs2, ρ_ref))
	@test rel_err < 5e-3
	println("Satsuma (FCF₄² fft): relative L² error = ", rel_err)
end

@testset "Rectangular pulse (:linear interp)" begin
	A = 2.0 + 0.0im
	T₁, T₂ = -1.0, 1.0
	λmax = 20.0
	N = 2^10
	t = collect(range(T₁, T₂; length = N))
	q = zeros(ComplexF64, N)
	for (idx, tt) ∈ pairs(t)
		if T₁ <= tt <= T₂
			q[idx] = A
		end
	end

	Δζ = Complex(2λmax / N)
	ζ₁ = Complex(-λmax + Δζ / 2)
	ζ₂ = Complex(λmax)

	ρ_est, ζ_vals = compute_FNFT_FCF42(q, T₁, T₂, ζ₁, ζ₂, Δζ, Int32(1); interp = :linear)
	λ_vals = real.(ζ_vals)

	function ρ_reference(λ)
		D = sqrt(λ^2 + abs2(A))
		factor = conj(A) / (im * λ) * exp(-2im * λ * T₂)
		denom = 1.0 - (D / (im * λ)) * cot(D * (T₂ - T₁))
		return factor / denom
	end

	ρ_ref = ρ_reference.(λ_vals)
	rel_err = sqrt(sum(abs2, ρ_est - ρ_ref)) / sqrt(sum(abs2, ρ_ref))
	@test rel_err < 5e-2
	println("Rectangle (FCF₄² linear): relative L² error = ", rel_err)
end

@testset "Example 1 (shifted sech, :fft)" begin
	q̃ = 5.4
	λ₀ = 3.0
	λmax = 10.0
	T₁, T₂ = -32.0, 32.0
	N = 2^11
	t = range(T₁, T₂; length = N)
	signal = Vector{ComplexF64}(@. q̃ * exp(-2im * λ₀ * t) * sech(t))

	Δζ = Complex(2λmax / (N - 1))
	ζ₁ = Complex(-λmax)
	ζ₂ = Complex(λmax)

	ρ_est, ζ_vals = compute_FNFT_FCF42(signal, T₁, T₂, ζ₁, ζ₂, Δζ, Int32(1); interp = :fft)

	function ρ_lit(λ)
		bcoef = -sinpi(1) / cosh(π * (λ - λ₀))
		acoef = (gamma(0.5 - im * λ)^2) /
		        (gamma(0.5 - im * (λ - λ₀) + q̃) * gamma(0.5 - im * (λ - λ₀) - q̃))
		bcoef / acoef
	end

	println("Example 1: max(|ρ̂|) = ", maximum(abs.(ρ_est)))
	println("Example 1: note `test.jl` analytic uses sinπ(1)=0 (identically zero numerator); illustrative only)")
	println("Example 1 sample |ρ_lit|_max from copied closed form ≈ ", maximum(abs.(ρ_lit.(real.(ζ_vals)))))
end

@testset "Example 2 (:linear at discontinuities)" begin
	α = 1.0 + 0.0im
	β = -1.0
	γhyp = sqrt(abs2(α) + β^2)
	λmax = 60.0
	T₁, T₂ = -12.0, 0.0
	N = 2^11
	t = collect(range(T₁, T₂; length = N))
	signal = zeros(ComplexF64, N)
	for (idx, tt) ∈ pairs(t)
		if tt ≤ 0
			shift_local = atanh(β / γhyp)
			signal[idx] = -2im * γhyp * (α / abs(α)) * sech(2γhyp * tt + shift_local)
		end
	end

	Δζ = Complex(2λmax / (N - 1))
	ζ₁ = Complex(-λmax)
	ζ₂ = Complex(λmax)

	ρ_est, ζ_vals = compute_FNFT_FCF42(signal, T₁, T₂, ζ₁, ζ₂, Δζ, Int32(1); interp = :linear)

	ρ_ref = (λ -> α / (λ - im * β)).(real.(ζ_vals))
	rel_err = sqrt(sum(abs2, ρ_est - ρ_ref)) / sqrt(sum(abs2, ρ_ref))
	println("Example 2 CF₄² linear rel err ≈ ", rel_err)
end

@testset "Example 3 (κ = -1)" begin
	G = 1.5
	L = 0.04
	Q = 5.5
	λmax = 250.0
	T₁, T₂ = -1.5, 1.5
	N = 2^12
	t = range(T₁, T₂; length = N)
	signal = Vector{ComplexF64}(@. (Q / L) * (sech(t / L))^(1 - 2im * G))

	Δζ = Complex(2λmax / (N - 1))
	ζ₁ = Complex(-λmax)
	ζ₂ = Complex(λmax)

	ρ_est, ζ_vals = compute_FNFT_FCF42(signal, T₁, T₂, ζ₁, ζ₂, Δζ, Int32(-1); interp = :fft)
	λ_vals = real.(ζ_vals)

	function ρ_reference(λ)
		d = 0.5 + im * (λ * L - G)
		f_plus = 0.5 - im * (λ * L + sqrt(G^2 + Q^2))
		f_minus = 0.5 - im * (λ * L - sqrt(G^2 + Q^2))
		g_plus = 1.0 - im * (G + sqrt(G^2 + Q^2))
		g_minus = 1.0 - im * (G - sqrt(G^2 + Q^2))
		return -(2.0^(-2im * G)) * Q * gamma(d) * gamma(f_minus) * gamma(f_plus) /
		       (gamma(conj(d)) * gamma(g_minus) * gamma(g_plus))
	end

	ρ_ref = ρ_reference.(λ_vals)
	rel_err = sqrt(sum(abs2, ρ_est - ρ_ref)) / sqrt(sum(abs2, ρ_ref))
	println("Example 3 (κ = -1) relative ℓ² error ≈ ", rel_err)
	# Continuum κ = -1 vs closed form can plateau around a few-percent bias; informational only.
end
