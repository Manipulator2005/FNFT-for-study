include(joinpath(@__DIR__, "..", "src", "FNFT_Pade4.jl"))
include(joinpath(@__DIR__, "..", "src", "FNFT_Pade3.jl"))
include(joinpath(@__DIR__, "..", "src", "FNFT_Cayley.jl"))
include(joinpath(@__DIR__, "..", "src", "FNFT_AL.jl"))
using .FNFT_Pade4
using .FNFT_Pade3
using .FNFT_Cayley
using .FNFT_AL
using LinearAlgebra
using SpecialFunctions
using Plots

# ==============================================================================
# Стенд для сходимости `relative L2 error vs N` (лог-лог) для всех 4 методов:
# Padé n=4, Padé n=3, Cayley, FNFT_AL — на 4-х стандартных тестовых сигналах.
#
# С правильной convention `q^(k) = τ^(k+1)·∂_t^k q` (статья Medvedev 2020) и `h≈15`
# (Pade4) / `h≈11` (Pade3) Pade-схемы достигают почти-машинной точности `~10⁻¹⁰`
# уже при N=1024 — на 8+ порядков лучше FNFT_AL. Cayley медленнее, но также сходится.
# ==============================================================================

function rel_l2_finite(ρ_est::AbstractVector, ρ_analytic::AbstractVector)
	mask = isfinite.(ρ_est) .& isfinite.(ρ_analytic)
	sum(mask) == 0 && return NaN
	d = (ρ_est - ρ_analytic)[mask]
	ra = ρ_analytic[mask]
	n = sqrt(sum(abs2, ra))
	n > 0 ? sqrt(sum(abs2, d)) / n : sqrt(sum(abs2, d))
end

# Параметры h: статья (Medvedev 2020) h≈15 для Pade4, h≈11 для Pade3.
# Для Cayley h_critical ≈ 3 — оптимально h=2.9 (на грани, но безопасно).
h_pade4(T₁, T₂, N) = 15.0
h_pade3(T₁, T₂, N) = 11.0
h_cayley(T₁, T₂, N) = 2.9

struct ErrTuple
	pe4::Vector{Float64}
	pe3::Vector{Float64}
	cay::Vector{Float64}
	al::Vector{Float64}
end

emptyerr() = ErrTuple(Float64[], Float64[], Float64[], Float64[])

function pushall!(e::ErrTuple, p4, p3, ca, al)
	push!(e.pe4, p4); push!(e.pe3, p3); push!(e.cay, ca); push!(e.al, al)
end

# ==============================================================================
# Test 1: Satsuma–Yajima
# ==============================================================================
function test_sy(; N::Int)
	A = 2.7; T₁ = -32.0; T₂ = 32.0; λmax = 10.0
	t = range(T₁, T₂, length = N)
	signal = ComplexF64.(A .* sech.(t))
	Δζ = Complex(2λmax / (N - 1))
	ζ_vals = -λmax .+ (0:N-1) .* (2λmax / (N - 1))
	ρ_an = ((λ) -> -(gamma(0.5 - im * λ + A) * gamma(0.5 - im * λ - A)) /
				   (gamma(0.5 - im * λ)^2) * sin(π * A) / cosh(π * λ)).(ζ_vals)
	ρ4 = compute_FNFT_Pade4(signal, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int(1); h = h_pade4(T₁,T₂,N))
	ρ3 = compute_FNFT_Pade3(signal, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int(1); h = h_pade3(T₁,T₂,N))
	ρc = compute_FNFT_Cayley(signal, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int(1); h = h_cayley(T₁,T₂,N))
	ρ_AL, _ = compute_FNFT_AL(signal, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int32(1);
		halved_timestep_extrapolation = false)
	return rel_l2_finite(ρ4, ρ_an), rel_l2_finite(ρ3, ρ_an),
	       rel_l2_finite(ρc, ρ_an), rel_l2_finite(ρ_AL, ρ_an)
end

# ==============================================================================
# Test 2: Rectangular pulse
# ==============================================================================
function test_rect(; N::Int)
	A = 2.0 + 0im; T₁ = -1.0; T₂ = 1.0; λmax = 20.0
	q = fill(A, N)
	Δζ = Complex(2λmax / N)
	ζ_vals = -λmax + real(Δζ) / 2 .+ (0:N-1) .* real(Δζ)
	ρ_an = ((λ) -> begin
		D = sqrt(λ^2 + abs2(A))
		factor = conj(A) / (im * λ) * exp(-2im * λ * T₂)
		denom = 1.0 - (D / (im * λ)) * cot(D * (T₂ - T₁))
		factor / denom
	end).(ζ_vals)
	ζ₁c = Complex(-λmax + real(Δζ) / 2)
	ρ4 = compute_FNFT_Pade4(q, T₁, T₂, ζ₁c, Complex(λmax), Δζ, Int(1); h = h_pade4(T₁,T₂,N))
	ρ3 = compute_FNFT_Pade3(q, T₁, T₂, ζ₁c, Complex(λmax), Δζ, Int(1); h = h_pade3(T₁,T₂,N))
	ρc = compute_FNFT_Cayley(q, T₁, T₂, ζ₁c, Complex(λmax), Δζ, Int(1); h = h_cayley(T₁,T₂,N))
	ρ_AL, _ = compute_FNFT_AL(q, T₁, T₂, ζ₁c, Complex(λmax), Δζ, Int32(1);
		halved_timestep_extrapolation = false)
	return rel_l2_finite(ρ4, ρ_an), rel_l2_finite(ρ3, ρ_an),
	       rel_l2_finite(ρc, ρ_an), rel_l2_finite(ρ_AL, ρ_an)
end

# ==============================================================================
# Test 3: Example 2 — sech-импульс с разрывом справа
# ==============================================================================
function test_ex2(; N::Int)
	α = 1.0 + 0im; β = -1.0; T₁ = -12.0; T₂ = 0.0; λmax = 60.0
	γ = sqrt(abs2(α) + β^2); shift = atanh(β / γ)
	t = range(T₁, T₂, length = N)
	q = zeros(ComplexF64, N)
	for (i, ti) in enumerate(t)
		ti <= 0 && (q[i] = -2im * γ * (α / abs(α)) * sech(2γ * ti + shift))
	end
	Δζ = Complex(2λmax / (N - 1))
	ζ_vals = -λmax .+ (0:N-1) .* (2λmax / (N - 1))
	ρ_an = ((λ) -> α / (λ - im * β)).(ζ_vals)
	ρ4 = compute_FNFT_Pade4(q, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int(1); h = h_pade4(T₁,T₂,N))
	ρ3 = compute_FNFT_Pade3(q, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int(1); h = h_pade3(T₁,T₂,N))
	ρc = compute_FNFT_Cayley(q, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int(1); h = h_cayley(T₁,T₂,N))
	ρ_AL, _ = compute_FNFT_AL(q, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int32(1);
		halved_timestep_extrapolation = false)
	return rel_l2_finite(ρ4, ρ_an), rel_l2_finite(ρ3, ρ_an),
	       rel_l2_finite(ρc, ρ_an), rel_l2_finite(ρ_AL, ρ_an)
end

# ==============================================================================
# Test 4: Example 3 — sech^{1-2iG}, κ = -1
# ==============================================================================
function test_ex3(; N::Int)
	G = 1.5; L = 0.04; Q = 5.5; T₁ = -1.5; T₂ = 1.5; λmax = 250.0
	t = range(T₁, T₂, length = N)
	signal = ComplexF64.((Q / L) .* (sech.(t ./ L)) .^ (1 .- 2im * G))
	Δζ = Complex(2λmax / (N - 1))
	ζ_vals = -λmax .+ (0:N-1) .* (2λmax / (N - 1))
	ρ_an = ((λ) -> begin
		d = 0.5 + im * (λ * L - G)
		fp = 0.5 - im * (λ * L + sqrt(G^2 + Q^2))
		fm = 0.5 - im * (λ * L - sqrt(G^2 + Q^2))
		gp = 1.0 - im * (G + sqrt(G^2 + Q^2))
		gm = 1.0 - im * (G - sqrt(G^2 + Q^2))
		-(2.0^(-2im * G)) * Q * gamma(d) * gamma(fm) * gamma(fp) / (gamma(conj(d)) * gamma(gm) * gamma(gp))
	end).(ζ_vals)
	# Для Ex3 (κ=-1) используем те же h, что и для остальных тестов: новая convention
	# работает корректно при h≈15 (Pade4) / h≈11 (Pade3).
	ρ4 = compute_FNFT_Pade4(signal, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int(-1); h = h_pade4(T₁,T₂,N))
	ρ3 = compute_FNFT_Pade3(signal, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int(-1); h = h_pade3(T₁,T₂,N))
	ρc = compute_FNFT_Cayley(signal, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int(-1); h = h_cayley(T₁,T₂,N))
	ρ_AL, _ = compute_FNFT_AL(signal, T₁, T₂, Complex(-λmax), Complex(λmax), Δζ, Int32(-1);
		halved_timestep_extrapolation = false)
	return rel_l2_finite(ρ4, ρ_an), rel_l2_finite(ρ3, ρ_an),
	       rel_l2_finite(ρc, ρ_an), rel_l2_finite(ρ_AL, ρ_an)
end

# ==============================================================================
# Сборка и сохранение лог-лог графика
# ==============================================================================
let
	ENV["GKSwstype"] = "100"
	Ns = 2 .^ (6:18)  # 64 .. 262144 (2^18 — предел при 8 GB RAM для Pade4)

	e_sy   = emptyerr(); e_rect = emptyerr()
	e_ex2  = emptyerr(); e_ex3  = emptyerr()

	println("=== L2 rel error vs N: Padé n=4 / Padé n=3 / Cayley / FNFT_AL ===")
	headers = ["P4", "P3", "Ca", "AL"]
	println(rpad("N", 6), "  | SY (",
		join(headers, "/"), ")  | Rect (", join(headers, "/"),
		")  | Ex2 (", join(headers, "/"), ")  | Ex3 (", join(headers, "/"), ")")
	for N in Ns
		t0 = time()
		p4_1, p3_1, c_1, a_1 = test_sy(; N = N); GC.gc()
		p4_2, p3_2, c_2, a_2 = test_rect(; N = N); GC.gc()
		p4_3, p3_3, c_3, a_3 = test_ex2(; N = N); GC.gc()
		p4_4, p3_4, c_4, a_4 = test_ex3(; N = N); GC.gc()
		pushall!(e_sy, p4_1, p3_1, c_1, a_1)
		pushall!(e_rect, p4_2, p3_2, c_2, a_2)
		pushall!(e_ex2, p4_3, p3_3, c_3, a_3)
		pushall!(e_ex3, p4_4, p3_4, c_4, a_4)
		fmt(p4, p3, ca, al) = string(round(p4, sigdigits=2), "/", round(p3, sigdigits=2),
			"/", round(ca, sigdigits=2), "/", round(al, sigdigits=2))
		dt = round(time() - t0, digits=1)
		println(rpad(N, 7), " | ",
			rpad(fmt(p4_1, p3_1, c_1, a_1), 30), "| ",
			rpad(fmt(p4_2, p3_2, c_2, a_2), 30), "| ",
			rpad(fmt(p4_3, p3_3, c_3, a_3), 30), "| ",
			rpad(fmt(p4_4, p3_4, c_4, a_4), 30), "| ",
			dt, "s")
		flush(stdout)
	end

	mask_finite(v) = isfinite.(v) .& (v .> 0)

	function ref_slope_clipped(Ns_arr, err_anchor, anchor_idx, p, ymin, ymax)
		τ = 1.0 ./ Float64.(Ns_arr); τ_a = τ[anchor_idx]
		raw = err_anchor .* (τ ./ τ_a) .^ p
		ys = [(y < ymin || y > ymax) ? NaN : y for y in raw]
		return ys
	end

	function plot_compare(title_str::String, et::ErrTuple;
			ylims = (1e-11, 10.0))
		m4 = mask_finite(et.pe4); m3 = mask_finite(et.pe3)
		mc = mask_finite(et.cay); ma = mask_finite(et.al)

		p = plot(;
			xscale = :log2, yscale = :log10, minorgrid = true,
			xlabel = "N", ylabel = "rel L2", title = title_str,
			ylims = ylims, legend = :outertopright,
			size = (1100, 480),
			titlefont = font(11), guidefont = font(10), tickfont = font(9),
			legendfont = font(8),
		)

		# Reference slopes anchored на AL[первая видимая точка].
		if any(ma)
			ymin, ymax = ylims
			idx = findfirst(ma)
			plot!(p, Ns, ref_slope_clipped(Ns, et.al[idx], idx, 2, ymin, ymax);
				linestyle = :dot, color = :gray, label = "O(τ²)")
			plot!(p, Ns, ref_slope_clipped(Ns, et.al[idx], idx, 6, ymin, ymax);
				linestyle = :dash, color = :gray, label = "O(τ⁶)")
		end

		# Линии всех 4 методов.
		any(ma) && plot!(p, Ns[ma], et.al[ma]; marker = :square, markersize = 7,
			color = :red, label = "FNFT_AL", linewidth = 2)
		any(m4) && plot!(p, Ns[m4], et.pe4[m4]; marker = :circle, markersize = 6,
			color = :royalblue, label = "Padé n=4", linewidth = 2)
		any(m3) && plot!(p, Ns[m3], et.pe3[m3]; marker = :diamond, markersize = 6,
			color = :darkorange, label = "Padé n=3", linewidth = 2)
		any(mc) && plot!(p, Ns[mc], et.cay[mc]; marker = :utriangle, markersize = 6,
			color = :seagreen, label = "Cayley", linewidth = 2)

		return p
	end

	p_sy = plot_compare("Test 1 Satsuma–Yajima (κ=+1, λmax=10, T=64)", e_sy)
	p_r  = plot_compare("Test 2 Rectangular pulse (κ=+1, A=2, T=2)", e_rect)
	p_e2 = plot_compare("Test 3 Example 2 — sech с разрывом справа (κ=+1)", e_ex2)
	p_e3 = plot_compare("Test 4 Example 3 — chirped sech^{1-2iG} (κ=-1, |q|peak=137.5)", e_ex3)

	combined = plot(p_sy, p_r, p_e2, p_e3; layout = (4, 1), size = (1100, 1920),
		left_margin = 8Plots.mm, right_margin = 4Plots.mm,
		top_margin = 4Plots.mm, bottom_margin = 4Plots.mm)
	out_png = joinpath(@__DIR__, "L2_error_vs_N.png")
	savefig(combined, out_png)
	println()
	println("Saved comparison plot to: ", out_png)
end
