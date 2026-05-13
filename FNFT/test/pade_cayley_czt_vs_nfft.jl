#!/usr/bin/env julia
# ============================================================================
# Эксперимент: замена NFFT (Keiner-Kunis-Potts) на CZT (Bluestein) для
# финальной оценки полиномов в `compute_FNFT_Pade4`, `compute_FNFT_Pade3`,
# `compute_FNFT_Cayley`.
#
# Контекст
# --------
# В Padé/Cayley финальный полином имеет степень `deg ≈ 24·N` (Pade4),
# `≈ 6·N` (Pade3), `≈ 1·N` (Cayley). Точки оценки лежат на единичной
# окружности в w-плоскости: `w_k = exp(2i·atan(τ·ζ_k/h))`. Эта сетка
# **нелинейна** в w/θ относительно равномерной ζ-сетки → стандартный
# Bluestein-CZT (требует arithmetic θ-grid) **напрямую не применим**.
#
# Чтобы сравнение было fair, перевернём задачу:
#   1) выберем ζ-сетку так, чтобы соответствующая θ_w-сетка была arithmetic;
#   2) CZT в такой постановке применим (точно, без интерполяции);
#   3) NFFT работает на любой ζ-сетке — оценим на той же.
# Тогда обе техники возвращают `P(w_k)` в одних и тех же точках,
# и сравнение `error vs analytic` корректно.
#
# Теоретическое ожидание:
#   error(CZT) ≈ |n²·θ_c|·ε  (chirp-таблица `c^(n²/2)` теряет точность)
#   error(NFFT) ≈ deg·log(N)·ε  (kernel-based, без `n²·θ`-усиления)
# При `deg ~ 24·N ~ 100k` и θ_c ~ 10⁻³ ожидаем `error(CZT) ~ 10⁻⁸..10⁻¹¹`.
#
# Результат:
#   test/pade_cayley_czt_vs_nfft_error_vs_N.png
#   test/pade_cayley_czt_vs_nfft_report.md
# ============================================================================

include(joinpath(@__DIR__, "..", "src", "FNFT_Pade4.jl"))
include(joinpath(@__DIR__, "..", "src", "FNFT_Pade3.jl"))
include(joinpath(@__DIR__, "..", "src", "FNFT_Cayley.jl"))
include(joinpath(@__DIR__, "..", "src", "FNFT_AL.jl"))

using .FNFT_Pade4
using .FNFT_Pade3
using .FNFT_Cayley
using .FNFT_AL: czt

using LinearAlgebra
using SpecialFunctions
using Printf
using Plots
ENV["GKSwstype"] = "100"

# ----------------------------------------------------------------------------
# 1. SY-сигнал и аналитика
# ----------------------------------------------------------------------------
const A_SY    = 2.7
const T1_SY   = -32.0
const T2_SY   =  32.0
const LMAX_SY = 10.0

function signal_sy(N::Int)
	t = range(T1_SY, T2_SY, length = N)
	ComplexF64.(A_SY .* sech.(t))
end

function rho_analytic_sy(ζ_vals::AbstractVector{<:Real})
	ρ_an = ComplexF64.(zero.(ζ_vals))
	for (i, λ) in enumerate(ζ_vals)
		ρ_an[i] = -(gamma(0.5 - im*λ + A_SY) * gamma(0.5 - im*λ - A_SY)) /
		           (gamma(0.5 - im*λ)^2) * sin(π*A_SY) / cosh(π*λ)
	end
	return ρ_an
end

# ----------------------------------------------------------------------------
# 2. ζ-сетка такая, что θ_w равномерно расположены
#
# θ_w = 2·atan(τ·ζ/h)  →  ζ = (h/τ)·tan(θ_w/2).
# Берём θ_k arithmetic от -θ_max до +θ_max (симметрично 0).
# θ_max выбираем так, чтобы соответствующее ζ_max ≈ LMAX_SY = 10.
# ----------------------------------------------------------------------------
function build_uniform_theta_grid(N::Int, h::Float64, τ::Float64, ζ_max_target::Float64)
	θ_max = 2 * atan(τ * ζ_max_target / h)
	θs = range(-θ_max, θ_max, length = N) |> collect
	ζs = (h / τ) .* tan.(θs ./ 2)
	return ζs, θs, θ_max, (2 * θ_max) / (N - 1)
end

# ----------------------------------------------------------------------------
# 3. CZT-evaluation полинома на arithmetic-θ-сетке
#
# `Polynomials.czt(coefs, α, c, N)` возвращает `Σ coefs[n+1] · (α·c^k)^{-n}`,
# то есть `X(α^{-1}·c^{-k})`. Чтобы получить `X(exp(+i·θ_k))` с
# θ_k = θ_min + k·Δθ, берём α = exp(-i·θ_min), c = exp(-i·Δθ).
# ----------------------------------------------------------------------------
function eval_at_theta_grid_via_czt(coefs::Vector{ComplexF64}, θs::AbstractVector{Float64})
	N = length(θs)
	θ_min = θs[1]
	Δθ    = (θs[end] - θ_min) / (N - 1)
	α = exp(-im * θ_min)
	c = exp(-im * Δθ)
	return czt(coefs, ComplexF64(α), ComplexF64(c), N)
end

# ----------------------------------------------------------------------------
# 4. Обёртка для Pade4 с выбираемым методом evaluation полиномов
#    (NFFT — оригинал; CZT — экспериментальная замена).
# ----------------------------------------------------------------------------
function compute_pade4_with_eval(signal::AbstractVector{ComplexF64}, T₁::Float64, T₂::Float64,
                                  ζ_grid::AbstractVector{Float64}, κ::Integer;
                                  method::Symbol = :nfft, h::Float64 = 15.0,
                                  nfft_m::Int = 12)
	M = length(signal)
	τ = (T₂ - T₁) / (M - 1)
	κ_int = Int(κ)

	ds = FNFT_Pade4.FNFT_Pade4_compute_derivative_storage(signal, τ, κ_int)
	mat_buf, lvls, tmp_mat = FNFT_Pade4.FNFT_Pade4_preallocate_memory(M - 1, Float64)
	FNFT_Pade4.FNFT_Pade4_initialize_S_matrices!(ds, mat_buf, h)
	FNFT_Pade4._normalize_level!(mat_buf[1])
	FNFT_Pade4.FNFT_Pade4_compute_S!(mat_buf, lvls, tmp_mat)
	S = mat_buf[end][1]

	a_coefs = S.a11.coeffs[1:(S.a11.deg + 1)]
	b_coefs = S.a21.coeffs[1:(S.a21.deg + 1)]

	if method === :nfft
		a = FNFT_Pade4._eval_root_at_w_grid(a_coefs, ζ_grid, h, τ; m = nfft_m)
		b = FNFT_Pade4._eval_root_at_w_grid(b_coefs, ζ_grid, h, τ; m = nfft_m)
	elseif method === :czt
		θs = 2 .* atan.(τ .* ζ_grid ./ h)
		a = eval_at_theta_grid_via_czt(a_coefs, θs)
		b = eval_at_theta_grid_via_czt(b_coefs, θs)
	else
		error("method must be :nfft or :czt, got $method")
	end

	@inbounds for k in eachindex(ζ_grid)
		ζ_k = ζ_grid[k]
		a[k] *= exp(im * ζ_k * (T₂ - T₁))
		b[k] *= exp(im * ζ_k * (-T₂ - T₁))
	end

	ρ = similar(b)
	τ2 = eps(Float64)
	@inbounds for k in eachindex(a)
		den = abs2(a[k]) + τ2
		ρ[k] = b[k] * conj(a[k]) / den
	end
	κ_int == -1 && FNFT_Pade4._apply_kappa_minus_one_convention!(ρ)
	return ρ
end

# ----------------------------------------------------------------------------
# 5. Аналогичная обёртка для Pade3.
# ----------------------------------------------------------------------------
function compute_pade3_with_eval(signal::AbstractVector{ComplexF64}, T₁::Float64, T₂::Float64,
                                  ζ_grid::AbstractVector{Float64}, κ::Integer;
                                  method::Symbol = :nfft, h::Float64 = 11.0,
                                  nfft_m::Int = 12)
	M = length(signal)
	τ = (T₂ - T₁) / (M - 1)
	κ_int = Int(κ)

	ds = FNFT_Pade3.FNFT_Pade3_compute_derivative_storage(signal, τ, κ_int)
	mat_buf, lvls, tmp_mat = FNFT_Pade3.FNFT_Pade3_preallocate_memory(M - 1, Float64)
	FNFT_Pade3.FNFT_Pade3_initialize_S_matrices!(ds, mat_buf, h)
	FNFT_Pade3._normalize_level!(mat_buf[1])
	FNFT_Pade3.FNFT_Pade3_compute_S!(mat_buf, lvls, tmp_mat)
	S = mat_buf[end][1]

	a_coefs = S.a11.coeffs[1:(S.a11.deg + 1)]
	b_coefs = S.a21.coeffs[1:(S.a21.deg + 1)]

	if method === :nfft
		a = FNFT_Pade3._eval_root_at_w_grid(a_coefs, ζ_grid, h, τ; m = nfft_m)
		b = FNFT_Pade3._eval_root_at_w_grid(b_coefs, ζ_grid, h, τ; m = nfft_m)
	elseif method === :czt
		θs = 2 .* atan.(τ .* ζ_grid ./ h)
		a = eval_at_theta_grid_via_czt(a_coefs, θs)
		b = eval_at_theta_grid_via_czt(b_coefs, θs)
	else
		error("method must be :nfft or :czt, got $method")
	end

	@inbounds for k in eachindex(ζ_grid)
		ζ_k = ζ_grid[k]
		a[k] *= exp(im * ζ_k * (T₂ - T₁))
		b[k] *= exp(im * ζ_k * (-T₂ - T₁))
	end

	ρ = similar(b)
	τ2 = eps(Float64)
	@inbounds for k in eachindex(a)
		den = abs2(a[k]) + τ2
		ρ[k] = b[k] * conj(a[k]) / den
	end
	κ_int == -1 && FNFT_Pade3._apply_kappa_minus_one_convention!(ρ)
	return ρ
end

# ----------------------------------------------------------------------------
# 6. Аналогичная обёртка для Cayley.
# ----------------------------------------------------------------------------
function compute_cayley_with_eval(signal::AbstractVector{ComplexF64}, T₁::Float64, T₂::Float64,
                                   ζ_grid::AbstractVector{Float64}, κ::Integer;
                                   method::Symbol = :nfft, h::Float64 = 2.9,
                                   nfft_m::Int = 12)
	M = length(signal)
	τ = (T₂ - T₁) / (M - 1)
	κ_int = Int(κ)

	ds = FNFT_Cayley.FNFT_Cayley_compute_derivative_storage(signal, τ, κ_int)
	mat_buf, lvls, tmp_mat = FNFT_Cayley.FNFT_Cayley_preallocate_memory(M - 1, Float64)
	FNFT_Cayley.FNFT_Cayley_initialize_S_matrices!(ds, mat_buf, h)
	FNFT_Cayley._normalize_level!(mat_buf[1])
	FNFT_Cayley.FNFT_Cayley_compute_S!(mat_buf, lvls, tmp_mat)
	S = mat_buf[end][1]

	a_coefs = S.a11.coeffs[1:(S.a11.deg + 1)]
	b_coefs = S.a21.coeffs[1:(S.a21.deg + 1)]

	if method === :nfft
		a = FNFT_Cayley._eval_root_at_w_grid(a_coefs, ζ_grid, h, τ; m = nfft_m)
		b = FNFT_Cayley._eval_root_at_w_grid(b_coefs, ζ_grid, h, τ; m = nfft_m)
	elseif method === :czt
		θs = 2 .* atan.(τ .* ζ_grid ./ h)
		a = eval_at_theta_grid_via_czt(a_coefs, θs)
		b = eval_at_theta_grid_via_czt(b_coefs, θs)
	else
		error("method must be :nfft or :czt, got $method")
	end

	@inbounds for k in eachindex(ζ_grid)
		ζ_k = ζ_grid[k]
		a[k] *= exp(im * ζ_k * (T₂ - T₁))
		b[k] *= exp(im * ζ_k * (-T₂ - T₁))
	end

	ρ = similar(b)
	τ2 = eps(Float64)
	@inbounds for k in eachindex(a)
		den = abs2(a[k]) + τ2
		ρ[k] = b[k] * conj(a[k]) / den
	end
	κ_int == -1 && FNFT_Cayley._apply_kappa_minus_one_convention!(ρ)
	return ρ
end

# ----------------------------------------------------------------------------
# 7. Метаданные методов
# ----------------------------------------------------------------------------
const METHODS = [
	(:Pade4,  compute_pade4_with_eval,  15.0, "Pade4 (h=15)",   :red),
	(:Pade3,  compute_pade3_with_eval,  11.0, "Pade3 (h=11)",   :royalblue),
	(:Cayley, compute_cayley_with_eval, 2.9,  "Cayley (h=2.9)", :seagreen),
]

# ----------------------------------------------------------------------------
# 8. Сходимость
# ----------------------------------------------------------------------------
const NS_CONV = [256, 512, 1024, 2048, 4096]
const VARIANTS = [:nfft, :czt]

function rel_l2(ρ_est, ρ_an)
	mask = isfinite.(ρ_est) .& isfinite.(ρ_an)
	sum(mask) == 0 && return NaN
	d = (ρ_est .- ρ_an)[mask]
	ra = ρ_an[mask]
	n = sqrt(sum(abs2, ra))
	n > 0 ? sqrt(sum(abs2, d)) / n : sqrt(sum(abs2, d))
end

function warmup!()
	for (name, fn, h_val, _, _) in METHODS
		signal = signal_sy(256)
		τ = (T2_SY - T1_SY) / 255
		ζs, _, _, _ = build_uniform_theta_grid(256, h_val, τ, LMAX_SY)
		_ = fn(signal, T1_SY, T2_SY, ζs, Int32(1); method = :nfft, h = h_val)
		_ = fn(signal, T1_SY, T2_SY, ζs, Int32(1); method = :czt,  h = h_val)
	end
	GC.gc()
end

function run_experiment()
	# results[(method, variant, N)] = (err, time)
	results = Dict{Tuple{Symbol, Symbol, Int}, NamedTuple{(:err, :time), Tuple{Float64, Float64}}}()

	println("\n", "="^80)
	println(" Эксперимент: Pade3 / Pade4 / Cayley — NFFT vs CZT")
	println("="^80)

	for (name, fn, h_val, _, _) in METHODS
		for N in NS_CONV
			signal = signal_sy(N)
			τ = (T2_SY - T1_SY) / (N - 1)
			ζs, θs, θmax, Δθ = build_uniform_theta_grid(N, h_val, τ, LMAX_SY)
			ρ_an = rho_analytic_sy(ζs)

			for v in VARIANTS
				t = @elapsed ρ = fn(signal, T1_SY, T2_SY, ζs, Int32(1); method = v, h = h_val)
				err = rel_l2(ρ, ρ_an)
				results[(name, v, N)] = (err = err, time = t)
				println(@sprintf("  %-7s %-5s  N=%-5d  θmax=%.3f  err=%.3e   t=%.3f s",
				                 String(name), uppercase(String(v)), N, θmax, err, t))
				flush(stdout); GC.gc()
			end
		end
	end
	return results
end

# ----------------------------------------------------------------------------
# 9. График
# ----------------------------------------------------------------------------
function plot_results(results::Dict)
	plt = plot(;
		xscale = :log2, yscale = :log10, minorgrid = true,
		xlabel = "N", ylabel = "rel L2",
		title = "Pade/Cayley: NFFT vs CZT (Satsuma-Yajima, κ=+1)",
		ylims = (1e-13, 1.0), legend = :outertopright,
		size = (1100, 620),
		titlefont = font(11), guidefont = font(10), tickfont = font(9),
		legendfont = font(8),
	)
	for (p, ls, lbl) in ((2, :dot, "O(τ²)"), (4, :dash, "O(τ⁴)"), (6, :dashdot, "O(τ⁶)"))
		ys = (1.0 ./ NS_CONV) .^ p
		anchor = ys[1] / 1e-2
		ys_norm = ys ./ anchor
		mask = (ys_norm .>= 1e-13) .& (ys_norm .<= 1.0)
		any(mask) && plot!(plt, NS_CONV[mask], ys_norm[mask];
			color = :gray, linestyle = ls, label = lbl, linewidth = 1)
	end

	for (name, _, _, label, color) in METHODS
		for v in VARIANTS
			ls = v === :nfft ? :solid : :dash
			marker = v === :nfft ? :circle : :utriangle
			xs = Int[]; ys = Float64[]
			for N in NS_CONV
				if haskey(results, (name, v, N))
					e = results[(name, v, N)].err
					if isfinite(e) && e > 0
						push!(xs, N); push!(ys, e)
					end
				end
			end
			isempty(xs) && continue
			plot!(plt, xs, ys; color = color, marker = marker, markersize = 6,
				linestyle = ls, linewidth = 2,
				label = "$label · $(uppercase(String(v)))")
		end
	end
	return plt
end

# ----------------------------------------------------------------------------
# 10. Отчёт
# ----------------------------------------------------------------------------
function write_report(results::Dict, path::String)
	open(path, "w") do io
		println(io, "# Эксперимент: NFFT vs CZT для Pade3 / Pade4 / Cayley\n")
		println(io, "Тест: Satsuma-Yajima `q(t) = 2.7·sech(t)`, T = [-32, 32], λmax ≈ 10, κ=+1.\n")
		println(io, "**ζ-сетка специально подобрана** так, чтобы θ_w-сетка была arithmetic")
		println(io, "(ζ_k = (h/τ)·tan(θ_k/2), θ_k arithmetic). Это позволяет применить")
		println(io, "стандартный Bluestein-CZT без интерполяционных приближений.\n")

		println(io, "## 1. Сходимость (rel L2)\n")
		println(io, "| метод | eval |", join([" N=$N |" for N in NS_CONV]),
		            " emp. rate (последние 2) |")
		println(io, "|---|---|", join([":---|" for _ in NS_CONV]), "---|")
		for (name, _, _, _, _) in METHODS
			for v in VARIANTS
				row = "| $name | $(uppercase(String(v))) |"
				vals = Float64[]
				for N in NS_CONV
					tup = get(results, (name, v, N), nothing)
					if tup === nothing
						row *= " — |"; push!(vals, NaN)
					else
						row *= " $(@sprintf("%.2e", tup.err)) |"; push!(vals, tup.err)
					end
				end
				rate_str = "—"
				if length(vals) >= 2 && all(isfinite, vals[end-1:end]) &&
				   all(>(0), vals[end-1:end])
					rate_str = @sprintf("%.2f", log2(vals[end-1] / vals[end]))
				end
				row *= " $rate_str |"
				println(io, row)
			end
		end

		println(io, "\n## 2. Время выполнения (сек)\n")
		println(io, "| метод | eval |", join([" N=$N |" for N in NS_CONV]))
		println(io, "|---|---|", join([":---|" for _ in NS_CONV]))
		for (name, _, _, _, _) in METHODS
			for v in VARIANTS
				row = "| $name | $(uppercase(String(v))) |"
				for N in NS_CONV
					tup = get(results, (name, v, N), nothing)
					row *= tup === nothing ? " — |" : " $(@sprintf("%.4f", tup.time)) |"
				end
				println(io, row)
			end
		end

		println(io, "\n## 3. CZT/NFFT — отношение ошибок (>1 = CZT хуже)\n")
		println(io, "| метод |", join([" N=$N |" for N in NS_CONV]))
		println(io, "|---|", join([":---|" for _ in NS_CONV]))
		for (name, _, _, _, _) in METHODS
			row = "| $name |"
			for N in NS_CONV
				en = get(results, (name, :nfft, N), nothing)
				ec = get(results, (name, :czt,  N), nothing)
				row *= (en === nothing || ec === nothing || en.err <= 0) ?
				       " — |" : " $(@sprintf("%.2f", ec.err / en.err)) |"
			end
			println(io, row)
		end
	end
end

# ----------------------------------------------------------------------------
# 11. Main
# ----------------------------------------------------------------------------
function main()
	println("Прогрев Julia...")
	warmup!()

	t0 = time()
	results = run_experiment()
	t_total = time() - t0

	plt = plot_results(results)
	out_png = joinpath(@__DIR__, "pade_cayley_czt_vs_nfft_error_vs_N.png")
	savefig(plt, out_png)
	@info "Saved plot: $out_png"

	report_path = joinpath(@__DIR__, "pade_cayley_czt_vs_nfft_report.md")
	write_report(results, report_path)
	@info "Saved report: $report_path"

	@info @sprintf("Полное время эксперимента: %.1f сек", t_total)
end

if abspath(PROGRAM_FILE) == @__FILE__
	main()
end
