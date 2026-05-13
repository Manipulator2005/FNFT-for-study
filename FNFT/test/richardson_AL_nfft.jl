#!/usr/bin/env julia
# ============================================================================
# Эксперимент: замена CZT (Bluestein) на NFFT (Keiner-Kunis-Potts) для оценки
# полиномов a(z), b(z) в `compute_FNFT_AL`.
#
# CZT vs NFFT
# ===========
# В оригинальной FNFT_AL для оценки финального полинома S.a11(z), S.a21(z) на
# `N` точках сетки `z_k = exp(i·ζ_k·ϵ)` используется Bluestein-CZT. Известная
# проблема CZT — chirp-таблица `c^(n²/2)` накапливает фазовую ошибку
# `|n²·θ_c|·ε` ≈ `3·10⁻¹¹` при больших `n`, что ломает значимые разряды.
# NFFT работает через kernel-based interpolation и сохраняет точность
# `~deg·log(N)·ε` (см. комментарий `_eval_root_at_w_grid` в `FNFT_Pade4.jl`).
#
# Этот скрипт сравнивает CZT и NFFT для оценки полиномов в `compute_FNFT_AL`
# при **halved_timestep_extrapolation=false** (один проход AL без двухсеточной комбинации)
# и **без внешней ромберговской комбинации по N** (только k=0).
#
# Результат:
#   test/richardson_AL_nfft_error_vs_N.png  — лог-лог error vs N
#   test/richardson_AL_nfft_report.md       — таблица rate'ов
# ============================================================================

include(joinpath(@__DIR__, "..", "src", "FNFT_AL.jl"))
using .FNFT_AL

using NFFT: plan_nfft
using LinearAlgebra
using SpecialFunctions
using Printf
using Plots
ENV["GKSwstype"] = "100"

# ----------------------------------------------------------------------------
# 1.   Тестовый сигнал — Satsuma-Yajima (κ=+1, гладкий, симметричный)
# ----------------------------------------------------------------------------
const A_SY    = 2.7
const T1_SY   = -32.0
const T2_SY   =  32.0
const LMAX_SY = 10.0

function signal_sy(N::Int)
	t = range(T1_SY, T2_SY, length = N)
	ComplexF64.(A_SY .* sech.(t))
end

function rho_analytic_sy(ζ_vals)
	ρ_an = ComplexF64.(zero.(ζ_vals))
	for (i, λ) in enumerate(ζ_vals)
		ρ_an[i] = -(gamma(0.5 - im*λ + A_SY) * gamma(0.5 - im*λ - A_SY)) /
		           (gamma(0.5 - im*λ)^2) * sin(π*A_SY) / cosh(π*λ)
	end
	return ρ_an
end

function lambda_grid(N0::Int)
	Δ = 2 * LMAX_SY / (N0 - 1)
	ζ_vals = -LMAX_SY .+ (0:N0-1) .* Δ
	return ζ_vals, Complex(Δ)
end

# ----------------------------------------------------------------------------
# 2.   NFFT-замена для CZT в AL
#
# **Convention CZT в `Polynomials.czt`** (важно для совместимости с
# существующими phase-сдвигами в `FNFT_AL.compute_FNFT_AL`):
# вычисляется `Y_k = Σ_n coefs[n+1] · (α·c^k)^{-n} = X(α^{-1}·c^{-k})`,
# то есть полином оценивается в **сопряжённых** точках
# `z̄_k = exp(−i·ζ_k·ϵ)`, а **не** `z_k = exp(+i·ζ_k·ϵ)`. Это особенность
# Bluestein-реализации CZT здесь — компенсируется фазовыми сдвигами после.
#
# Чтобы заменить CZT на NFFT без переписывания phase-логики `FNFT_AL`,
# NFFT-оценка должна давать **тот же conjugate** ответ. Достигается через
# отрицательные нормированные частоты:
#
#       xs_k = −(ζ_k · ϵ) / (2π)        (затем приведённое modulo 1)
#
# Тогда NFFT с `plan_nfft(-xs, ...)` + post-factor возвращает
# `Σ coefs[i+1] · exp(2πi·xs·i) = Σ coefs[i+1] · exp(−i·ζ·ϵ·i) = X(z̄)`.
# ----------------------------------------------------------------------------
"""
    _eval_AL_at_z_grid(coefs, ζ_vals, ϵ; m=12)

NFFT-оценка полинома `P(z) = Σ coefs[i+1] · z^i` на сетке `z̄_k = exp(−i·ζ_k·ϵ)`
(совпадает с convention `Polynomials.czt`). Параметр `m` — bandwidth NFFT-ядра
(больше → точнее; `m=12` ≈ машинная точность).
"""
function _eval_AL_at_z_grid(coefs::Vector{ComplexF64}, ζ_vals::AbstractVector{<:Number},
                            ϵ::Float64; m::Int = 12)
	# Знак минус для совместимости с convention CZT (X(z̄) вместо X(z))
	xs = Float64[mod(-real(ζ) * ϵ / (2π) + 0.5, 1.0) - 0.5 for ζ in ζ_vals]
	Lc = length(coefs)
	halfL = Lc ÷ 2
	plan = plan_nfft(-xs, (Lc,); m = m)
	raw = plan * coefs
	twoπ = 2π
	return ComplexF64[exp(im * twoπ * xs[j] * halfL) * raw[j] for j in eachindex(xs)]
end

# ----------------------------------------------------------------------------
# 3.   Полная NFFT-версия compute_FNFT_AL.
#      Повторяет structure compute_FNFT_AL, но финальная оценка `a(z), b(z)`
#      делается через NFFT вместо CZT.
# ----------------------------------------------------------------------------
function compute_FNFT_AL_nfft_cont(signal, T₁, T₂, ζ₁, ζ₂, Δζ, buffer, lvl_arr,
                                    tmp_mat, κ, hp; nfft_m::Int = 12)
	N = length(signal)
	ϵ = (T₂ - T₁) / (N - 1)

	# инициализация листового уровня + композиция S-матриц (то же что в FNFT_AL)
	FNFT_AL.initialize_S_matrices!(signal, ϵ, buffer, κ)
	FNFT_AL.compute_S!(signal, buffer, lvl_arr, tmp_mat)
	S = buffer[end][1]

	# Замена CZT на NFFT
	ζ_vals = real(ζ₁) .+ (0:(hp-1)) .* real(Δζ)
	a_coefs = S.a11.coeffs[1:(S.a11.deg + 1)]
	b_coefs = S.a21.coeffs[1:(S.a21.deg + 1)]
	a = _eval_AL_at_z_grid(a_coefs, ζ_vals, ϵ; m = nfft_m)
	b = _eval_AL_at_z_grid(b_coefs, ζ_vals, ϵ; m = nfft_m)

	# Phase move (как в оригинале)
	phase_a      = exp(im * ζ₁ * (T₂ - T₁))
	phase_b      = exp(im * ζ₁ * (-T₂ - T₁))
	phase_a_step = exp(im * Δζ * (T₂ - T₁))
	phase_b_step = exp(im * Δζ * (-T₂ - T₁))
	@inbounds for k in 1:hp
		a[k] *= phase_a
		b[k] *= phase_b
		phase_a *= phase_a_step
		phase_b *= phase_b_step
	end

	ρ = similar(b)
	τ2 = eps(Float64)
	@inbounds for k in eachindex(a)
		den = abs2(a[k]) + τ2
		ρ[k] = b[k] * conj(a[k]) / den
	end
	return ρ
end

function compute_FNFT_AL_nfft(signal::AbstractVector{ComplexF64}, T₁::Float64, T₂::Float64,
                              ζ₁::ComplexF64, ζ₂::ComplexF64, Δζ::ComplexF64, κ::Integer;
                              nfft_m::Int = 12)
	M₀ = length(signal)
	buf, lvls, tmp = FNFT_AL.preallocate_memory(M₀, Float64)
	ρ = compute_FNFT_AL_nfft_cont(signal, T₁, T₂, ζ₁, ζ₂, Δζ, buf, lvls, tmp, κ, M₀;
	                              nfft_m = nfft_m)
	if κ == -1
		FNFT_AL.convention_transform_kappa_minus_one!(ρ)
	end
	return ρ
end

# ----------------------------------------------------------------------------
# 4.   Запуск AL на сетке Nj (variant — :czt или :nfft)
# ----------------------------------------------------------------------------
function run_AL(variant::Symbol, N::Int, ζ₁::ComplexF64, ζ₂::ComplexF64, Δζ::ComplexF64)
	q = signal_sy(N)
	if variant === :czt
		ρ, _ = FNFT_AL.compute_FNFT_AL(q, T1_SY, T2_SY, ζ₁, ζ₂, Δζ, Int32(1);
		                                halved_timestep_extrapolation = false)
		return ρ
	elseif variant === :nfft
		return compute_FNFT_AL_nfft(q, T1_SY, T2_SY, ζ₁, ζ₂, Δζ, Int32(1); nfft_m = 12)
	else
		error("variant must be :czt or :nfft, got $variant")
	end
end

# ----------------------------------------------------------------------------
# 5.   Romberg-экстраполяция (та же что в richardson_study.jl)
#      factor = 2^(p·m), p = 2 для AL.
# ----------------------------------------------------------------------------
function romberg_AL(variant::Symbol, N0::Int, k_levels::Int; p_local::Int = 2)
	ζ_vals, Δζ = lambda_grid(N0)
	ζ₁ = Complex(ζ_vals[1]); ζ₂ = Complex(ζ_vals[end])

	rhos = Vector{Vector{ComplexF64}}(undef, k_levels + 1)
	t_total = 0.0
	for j in 0:k_levels
		Nj = N0 * 2^j
		t_total += @elapsed begin
			ρ_full = run_AL(variant, Nj, ζ₁, ζ₂, Δζ)
			rhos[j+1] = ρ_full[1:N0]
		end
		GC.gc()
	end

	T_table = copy(rhos)
	for m in 1:k_levels
		new_table = Vector{Vector{ComplexF64}}(undef, k_levels + 1 - m)
		factor = Float64(2)^(p_local * m)
		denom  = factor - 1.0
		for j in 1:(k_levels + 1 - m)
			a = T_table[j]; b = T_table[j+1]
			c = similar(a)
			@inbounds for i in eachindex(c)
				c[i] = (factor * b[i] - a[i]) / denom
			end
			new_table[j] = c
		end
		T_table = new_table
	end
	return T_table[1], t_total
end

function rel_l2(ρ_est, ρ_an)
	mask = isfinite.(ρ_est) .& isfinite.(ρ_an)
	sum(mask) == 0 && return NaN
	d = (ρ_est .- ρ_an)[mask]
	ra = ρ_an[mask]
	n = sqrt(sum(abs2, ra))
	n > 0 ? sqrt(sum(abs2, d)) / n : sqrt(sum(abs2, d))
end

# ----------------------------------------------------------------------------
# 6.   Эксперимент
# ----------------------------------------------------------------------------
const NS_CONV     = [256, 512, 1024, 2048, 4096, 8192]
# Только базовая сетка: в `compute_FNFT_AL` задано `halved_timestep_extrapolation=false`; без Romberg по N.
const K_LEVELS_AL = [0]
const VARIANTS    = [:czt, :nfft]

function warmup!()
	# по одному запуску каждого variant, чтобы прогреть Julia compile
	for v in VARIANTS
		_ = run_AL(v, 256, Complex(-LMAX_SY), Complex(LMAX_SY),
		           Complex(2 * LMAX_SY / 255))
	end
	GC.gc()
end

function run_experiment()
	results = Dict{Tuple{Symbol,Int,Int}, Float64}()  # (variant, k_levels, N) → err
	timings = Dict{Tuple{Symbol,Int,Int}, Float64}()  # (variant, k_levels, N) → t

	println("\n", "="^78)
	println(" Эксперимент: AL (halved_timestep_extrapolation=false) — CZT vs NFFT")
	println("="^78)

	for N0 in NS_CONV
		ζ_vals, _ = lambda_grid(N0)
		ρ_an = rho_analytic_sy(ζ_vals)
		for variant in VARIANTS
			for k in K_LEVELS_AL
				ρ, t = romberg_AL(variant, N0, k)
				err = rel_l2(ρ, ρ_an)
				results[(variant, k, N0)] = err
				timings[(variant, k, N0)] = t
				println(@sprintf("  AL %-4s k=%d  N=%-5d  err = %.3e   t = %.3f s",
				                 String(variant), k, N0, err, t))
				flush(stdout); GC.gc()
			end
		end
	end
	return results, timings
end

# ----------------------------------------------------------------------------
# 7.   График
# ----------------------------------------------------------------------------
function plot_results(results::Dict)
	plt = plot(;
		xscale = :log2, yscale = :log10, minorgrid = true,
		xlabel = "N", ylabel = "rel L2",
		title = "AL (halved_timestep_extrapolation=false): CZT vs NFFT (Satsuma-Yajima, κ=+1)",
		ylims = (1e-13, 10.0), legend = :outertopright,
		size = (1100, 620),
		titlefont = font(11), guidefont = font(10), tickfont = font(9),
		legendfont = font(8),
	)

	# Reference O(τ^p) lines
	for (p, ls, lbl) in ((1, :dot, "O(τ¹)"),
	                     (2, :dot, "O(τ²)"),
	                     (4, :dash, "O(τ⁴)"),
	                     (6, :dashdot, "O(τ⁶)"))
		ys = (1.0 ./ NS_CONV) .^ p
		anchor = ys[1] / 1e-1
		ys_norm = ys ./ anchor
		mask = (ys_norm .>= 1e-13) .& (ys_norm .<= 10.0)
		any(mask) && plot!(plt, NS_CONV[mask], ys_norm[mask];
			color = :gray, linestyle = ls, label = lbl, linewidth = 1)
	end

	# CZT — сплошные, NFFT — пунктирные; цвет по уровню k (здесь только k=0).
	colors = Dict(0 => :red, 1 => :royalblue, 2 => :darkorange, 3 => :seagreen)
	markers = Dict(:czt => :circle, :nfft => :utriangle)

	for variant in VARIANTS
		ls = (variant === :czt) ? :solid : :dash
		for k in K_LEVELS_AL
			xs = Int[]; ys = Float64[]
			for N in NS_CONV
				if haskey(results, (variant, k, N))
					v = results[(variant, k, N)]
					if isfinite(v) && v > 0
						push!(xs, N); push!(ys, v)
					end
				end
			end
			isempty(xs) && continue
			lbl = "AL $(uppercase(String(variant)))  k=$k"
			plot!(plt, xs, ys; color = colors[k],
				marker = markers[variant], markersize = 6,
				linestyle = ls, linewidth = 2,
				label = lbl)
		end
	end
	return plt
end

# ----------------------------------------------------------------------------
# 8.   Машинно-читаемый отчёт
# ----------------------------------------------------------------------------
function write_report(results::Dict, timings::Dict, path::String)
	open(path, "w") do io
		println(io, "# Эксперимент: AL (halved_timestep_extrapolation=false) — CZT vs NFFT\n")
		println(io, "Тест: Satsuma-Yajima `q(t) = 2.7·sech(t)`, T = [-32, 32], λmax = 10, κ=+1.\n")

		println(io, "## 1. Сходимость (rel L2)\n")
		println(io, "| вариант | k |", join([" N=$N |" for N in NS_CONV]),
		            " emp. rate (последние 2) |")
		println(io, "|---|---|", join([":---|" for _ in NS_CONV]), "---|")
		for variant in VARIANTS
			for k in K_LEVELS_AL
				row = "| $(uppercase(String(variant))) | $k |"
				vals = Float64[]
				for N in NS_CONV
					v = get(results, (variant, k, N), NaN)
					row *= isfinite(v) ? " $(@sprintf("%.2e", v)) |" : " — |"
					push!(vals, v)
				end
				rate_str = "—"
				if length(vals) >= 2 && all(isfinite, vals[end-1:end]) && all(>(0), vals[end-1:end])
					rate_str = @sprintf("%.2f", log2(vals[end-1] / vals[end]))
				end
				row *= " $rate_str |"
				println(io, row)
			end
		end

		println(io, "\n## 2. Время выполнения (сек)\n")
		println(io, "| вариант | k |", join([" N=$N |" for N in NS_CONV]))
		println(io, "|---|---|", join([":---|" for _ in NS_CONV]))
		for variant in VARIANTS
			for k in K_LEVELS_AL
				row = "| $(uppercase(String(variant))) | $k |"
				for N in NS_CONV
					v = get(timings, (variant, k, N), NaN)
					row *= isfinite(v) ? " $(@sprintf("%.4f", v)) |" : " — |"
				end
				println(io, row)
			end
		end

		println(io, "\n## 3. Сравнение CZT vs NFFT при том же (k, N)\n")
		println(io, "| k |", join([" N=$N (NFFT/CZT) |" for N in NS_CONV]))
		println(io, "|---|", join([":---|" for _ in NS_CONV]))
		for k in K_LEVELS_AL
			row = "| $k |"
			for N in NS_CONV
				ec = get(results, (:czt,  k, N), NaN)
				en = get(results, (:nfft, k, N), NaN)
				row *= (isfinite(ec) && isfinite(en) && ec > 0) ?
				       " $(@sprintf("%.2f", en/ec)) |" : " — |"
			end
			println(io, row)
		end
	end
end

# ----------------------------------------------------------------------------
# 9.   Main
# ----------------------------------------------------------------------------
function main()
	println("Прогрев Julia...")
	warmup!()

	t0 = time()
	results, timings = run_experiment()
	t_total = time() - t0

	plt = plot_results(results)
	out_png = joinpath(@__DIR__, "richardson_AL_nfft_error_vs_N.png")
	savefig(plt, out_png)
	@info "Saved plot: $out_png"

	report_path = joinpath(@__DIR__, "richardson_AL_nfft_report.md")
	write_report(results, timings, report_path)
	@info "Saved report: $report_path"

	@info @sprintf("Полное время эксперимента: %.1f сек", t_total)
end

if abspath(PROGRAM_FILE) == @__FILE__
	main()
end
