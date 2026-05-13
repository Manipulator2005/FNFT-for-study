#!/usr/bin/env julia
# ============================================================================
# Исследование экстраполяции Ричардсона для всех 4 алгоритмов FNFT.
#
# Что измеряется
# ==============
# 1.  Влияние Richardson-расширения для AL (k = 0, 1, 2, 3, ...).
#     Эмпирически устанавливаем локальный порядок и оцениваем,
#     рационально ли «догонять» Padé/Cayley только за счёт экстраполяции.
# 2.  Время и память каждого алгоритма; извлекаем константу C
#     в асимптотической оценке  T(N) ≈ C · N · log²(N).
# 3.  Влияние Richardson-расширения для Padé n=4 / Padé n=3 / Cayley
#     (без расширения они уже O(τ⁶)). Проверяем, можно ли поднять
#     точность ещё выше малой ценой.
#
# Запуск:
#     julia --project=. -t 4 test/richardson_study.jl
# Результаты:
#     test/richardson_error_vs_N.png
#     test/richardson_time_vs_N.png
#     test/richardson_constants.csv
#     test/richardson_report.md
# ============================================================================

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
using Printf
using Plots
ENV["GKSwstype"] = "100"

# ----------------------------------------------------------------------------
# 1.   Аналитический тестовый сигнал (Satsuma-Yajima, κ=+1)
#      Гладкий, симметричный, без разрывов на границе → корректно работает
#      и FFT-midpoint (для Padé), и линейное переапсемплирование (для AL).
# ----------------------------------------------------------------------------
const A_SY  = 2.7
const T1_SY = -32.0
const T2_SY =  32.0
const LMAX_SY = 10.0

function signal_sy(N::Int)
	t = range(T1_SY, T2_SY, length = N)
	ComplexF64.(A_SY .* sech.(t))
end

function rho_analytic_sy(ζ_vals)
	ρ_an = similar(ComplexF64.(ζ_vals))
	for (i, λ) in enumerate(ζ_vals)
		ρ_an[i] = -(gamma(0.5 - im*λ + A_SY) * gamma(0.5 - im*λ - A_SY)) /
		           (gamma(0.5 - im*λ)^2) * sin(π*A_SY) / cosh(π*λ)
	end
	return ρ_an
end

# Сетка λ длины N₀, общая для всех уровней Romberg.
function lambda_grid(N0::Int)
	Δ = 2 * LMAX_SY / (N0 - 1)
	ζ_vals = -LMAX_SY .+ (0:N0-1) .* Δ
	return ζ_vals, Complex(Δ)
end

# ----------------------------------------------------------------------------
# 2.   Запуск одного алгоритма. Возвращает ρ длины N₀ на общей λ-сетке.
#      Сигнал генерируется ТОЧНО (через signal_sy(N)), а не интерполяцией —
#      это критично для корректности Richardson-экстраполяции более чем
#      первого порядка (линейная интерполяция вносит погрешность O(τ²)).
# ----------------------------------------------------------------------------
function run_method_at_N(method::Symbol, N::Int, ζ₁::Complex, ζ₂::Complex,
                          Δζ::Complex)
	q = signal_sy(N)
	if method === :AL
		ρ, _ = compute_FNFT_AL(q, T1_SY, T2_SY, ζ₁, ζ₂, Δζ, Int32(1);
			halved_timestep_extrapolation = false)  # базовый AL; Romberg снаружи
		return ρ
	elseif method === :Pade4
		return compute_FNFT_Pade4(q, T1_SY, T2_SY, ζ₁, ζ₂, Δζ, Int(1); h = 15.0)
	elseif method === :Pade3
		return compute_FNFT_Pade3(q, T1_SY, T2_SY, ζ₁, ζ₂, Δζ, Int(1); h = 11.0)
	elseif method === :Cayley
		return compute_FNFT_Cayley(q, T1_SY, T2_SY, ζ₁, ζ₂, Δζ, Int(1); h = 2.9)
	else
		error("unknown method: $method")
	end
end

# ----------------------------------------------------------------------------
# 3.   Romberg-экстраполяция произвольного количества уровней.
#
# Берём k_levels + 1 решений на сетках N₀, 2N₀, 4N₀, …, (2^k)·N₀.
# Сетка λ длины N₀ — одна и та же на всех уровнях, чтобы решения сравнивались
# поэлементно. Сигнал на каждой сетке генерируется аналитически (без
# интерполяции — иначе вносится `O(τ²)`-ошибка апсемплинга).
#
# Romberg-формула (standard, для разложения ошибки по чётным степеням h):
#
#   T[0,j] = ρ_j                                      (h_j = h₀ / 2^j)
#   T[m,j] = (2^{p·m}·T[m-1,j+1] − T[m-1,j]) / (2^{p·m} − 1)
#
# Эта форма убирает ведущий член h^p на m-м уровне (т.к. множитель 2^{p·m}
# точно компенсирует уменьшение в 2^p при удвоении сетки).
# Каждое экстраполирование увеличивает порядок на p (если ошибка
# раскладывается строго по h^p, h^{2p}, h^{3p}, …):
#   • AL — теоретически O(τ²) с разложением по h², h⁴, h⁶, …
#     → R(k) даёт O(τ^{2(k+1)}) при k уровнях.
#   • Padé n=4 / n=3 / Cayley — O(τ⁶) с тем же типом разложения
#     → R(k) даёт O(τ^{6(k+1)}).
# ----------------------------------------------------------------------------
"""
    romberg_levels(method, N0, k_levels, p_local)

Возвращает (ρ_extrap, t_compute_only). ρ-длина = N₀.
"""
function romberg_levels(method::Symbol, N0::Int, k_levels::Int, p_local::Int)
	ζ_vals, Δζ = lambda_grid(N0)
	ζ₁ = Complex(ζ_vals[1]); ζ₂ = Complex(ζ_vals[end])

	# Решения на разных сетках. `Nj = N0 * 2^j` (степени 2 при N0 степень 2):
	# внутренние S-tree буфера работают надёжнее при power-of-2 длинах сигнала.
	#
	# **Тонкость**: внутри `compute_FNFT_*` ζ-grid длины = length(signal) = Nj.
	# При фиксированном Δζ это значит более «крупная» сетка покрывает больший
	# диапазон ζ. Базовая физическая λ-сетка длины N₀ совпадает с **первыми
	# N₀ точками** output на любой Nj-сетке (т.к. шаг Δζ один и тот же).
	# Поэтому усечение `ρ[1:N₀]` корректно переводит решение на общую λ-сетку.
	rhos = Vector{Vector{ComplexF64}}(undef, k_levels + 1)
	t_total = 0.0
	for j in 0:k_levels
		Nj = N0 * 2^j
		t_total += @elapsed begin
			ρ_full = run_method_at_N(method, Nj, ζ₁, ζ₂, Δζ)
			rhos[j+1] = ρ_full[1:N0]   # усечение до базовой λ-сетки длины N₀
		end
		GC.gc()
	end

	# Romberg-таблица. Стандартная формула:
	#   T[m,j] = (2^{p·m} · T[m-1,j+1] − T[m-1,j]) / (2^{p·m} − 1)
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

# ----------------------------------------------------------------------------
# 4.   Память: peak allocations за один полный romberg_levels (через @allocated).
# ----------------------------------------------------------------------------
function memory_for_romberg(method::Symbol, N0::Int, k_levels::Int, p_local::Int)
	GC.gc(); GC.gc()
	mem = @allocated romberg_levels(method, N0, k_levels, p_local)
	return mem  # bytes
end

# ----------------------------------------------------------------------------
# 5.   Метрика ошибки и фильтрация
# ----------------------------------------------------------------------------
function rel_l2(ρ_est, ρ_an)
	mask = isfinite.(ρ_est) .& isfinite.(ρ_an)
	sum(mask) == 0 && return NaN
	d = (ρ_est .- ρ_an)[mask]
	ra = ρ_an[mask]
	n = sqrt(sum(abs2, ra))
	n > 0 ? sqrt(sum(abs2, d)) / n : sqrt(sum(abs2, d))
end

# ----------------------------------------------------------------------------
# 6.   Конфигурация исследования
# ----------------------------------------------------------------------------
# Локальный порядок каждой схемы (статья и наши L2_error_vs_N результаты).
# AL — O(τ²); Pade4/Pade3/Cayley — O(τ⁶).
const P_LOCAL = Dict(:AL => 2, :Pade4 => 6, :Pade3 => 6, :Cayley => 6)

# Уровни Richardson, которые исследуем для каждого метода.
# Теоретически для AL k=2 должно дать O(τ⁶); проверим эмпирически.
const K_LEVELS_AL    = [0, 1, 2, 3]
const K_LEVELS_PADE  = [0, 1]            # k=1 — это уже O(τ¹²); упрётся в float floor
const K_LEVELS_CAY   = [0, 1]

# Сетки N — все степени 2 (требование внутренних S-tree буферов).
const NS_CONV = [256, 512, 1024, 2048]

# Для бенчмарков времени
const NS_BENCH = [512, 1024, 2048, 4096, 8192]

# ----------------------------------------------------------------------------
# 7.   Прогрев Julia (компиляция) — один раз
# ----------------------------------------------------------------------------
function warmup!()
	for method in (:AL, :Pade4, :Pade3, :Cayley)
		_ = run_method_at_N(method, 256, Complex(-LMAX_SY), Complex(LMAX_SY),
		                    Complex(2*LMAX_SY/255))
	end
	GC.gc()
end

# ----------------------------------------------------------------------------
# 8.   Эксперимент 1. Сходимость (error vs N) для всех (method, k_levels)
# ----------------------------------------------------------------------------
function run_convergence_study()
	println("\n", "="^78)
	println(" Эксперимент 1: сходимость error vs N")
	println("="^78)

	results = Dict{Tuple{Symbol,Int,Int}, Float64}()  # (method, k_levels, N) → err

	configs = []
	for k in K_LEVELS_AL
		push!(configs, (:AL, k))
	end
	for k in K_LEVELS_PADE
		push!(configs, (:Pade4, k))
		push!(configs, (:Pade3, k))
	end
	for k in K_LEVELS_CAY
		push!(configs, (:Cayley, k))
	end

	for N0 in NS_CONV
		ζ_vals, _ = lambda_grid(N0)
		ρ_an = rho_analytic_sy(ζ_vals)
		for (method, k_levels) in configs
			p = P_LOCAL[method]
			# Skip too expensive: AL+R(k=3) на N=4096 → 32k mesh ≈ много
			max_finest = 2^k_levels * (N0 - 1) + 1
			if max_finest > 32768
				println(@sprintf("  %s+R(k=%d) N=%d: SKIP (finest mesh %d > 32768)",
				                 method, k_levels, N0, max_finest))
				continue
			end
			ρ_extrap, _ = romberg_levels(method, N0, k_levels, p)
			err = rel_l2(ρ_extrap, ρ_an)
			results[(method, k_levels, N0)] = err
			println(@sprintf("  %-7s R(k=%d)  N=%-5d  err = %.3e",
			                 method, k_levels, N0, err))
			flush(stdout); GC.gc()
		end
	end
	return results
end

# ----------------------------------------------------------------------------
# 9.   Эксперимент 2. Время и память (для оценки константы в C·N log²N)
# ----------------------------------------------------------------------------
function run_benchmark_study()
	println("\n", "="^78)
	println(" Эксперимент 2: время и память (для константы C в C·N·log²N)")
	println("="^78)

	timing = Dict{Tuple{Symbol,Int,Int}, Float64}()    # (method, k_levels, N) → t [sec]
	memory = Dict{Tuple{Symbol,Int,Int}, Int}()         # bytes

	# Для бенчмарка интересны только базовый (k=0) и пара с Richardson.
	configs = [
		(:AL,     0), (:AL,     1), (:AL,     2),
		(:Pade4,  0), (:Pade4,  1),
		(:Pade3,  0), (:Pade3,  1),
		(:Cayley, 0), (:Cayley, 1),
	]

	for N0 in NS_BENCH
		for (method, k_levels) in configs
			max_finest = 2^k_levels * (N0 - 1) + 1
			if max_finest > 32768
				continue
			end
			p = P_LOCAL[method]
			# Время: 3 запуска, берём минимум (устраняет шум)
			t_runs = Float64[]
			for _ in 1:3
				_, t = romberg_levels(method, N0, k_levels, p)
				push!(t_runs, t)
				GC.gc()
			end
			t_min = minimum(t_runs)
			timing[(method, k_levels, N0)] = t_min

			# Память — отдельный запуск
			mem = memory_for_romberg(method, N0, k_levels, p)
			memory[(method, k_levels, N0)] = mem
			GC.gc()

			println(@sprintf("  %-7s R(k=%d)  N=%-5d  t = %8.4f s   mem = %6.1f MB",
			                 method, k_levels, N0, t_min, mem/1024^2))
			flush(stdout)
		end
	end
	return timing, memory
end

# ----------------------------------------------------------------------------
# 10.  Извлечение константы C в T(N) ≈ C · N · log₂²(N)
#      Берём асимптотические точки (последние 2-3 N), вычисляем C = T / (N log²N),
#      берём медиану. Это устраняет subleading O(N log N) и O(N) члены.
# ----------------------------------------------------------------------------
function extract_constants(timing::Dict)
	consts = Dict{Tuple{Symbol,Int}, Float64}()
	# Группируем по (method, k_levels), берём 3 наибольших N
	keys_arr = collect(keys(timing))
	by_mk = Dict{Tuple{Symbol,Int}, Vector{Tuple{Int,Float64}}}()
	for (m, k, N) in keys_arr
		push!(get!(by_mk, (m, k), Tuple{Int,Float64}[]), (N, timing[(m,k,N)]))
	end
	for ((m, k), pts) in by_mk
		sort!(pts; by = x -> x[1])
		isempty(pts) && continue
		take_pts = pts[max(1,end-2):end]   # последние 1..3 точек
		ratios = [t / (N * log2(N)^2) for (N, t) in take_pts]
		consts[(m, k)] = sum(ratios) / length(ratios)
	end
	return consts
end

# ----------------------------------------------------------------------------
# 11.  Графики и отчёт
# ----------------------------------------------------------------------------
function plot_convergence(results::Dict)
	# 4 кривые AL для разных k_levels + 2 для Pade4 + 2 для Pade3 + 2 для Cayley
	plt = plot(;
		xscale = :log2, yscale = :log10, minorgrid = true,
		xlabel = "N", ylabel = "rel L2",
		title  = "Сходимость error vs N (Satsuma-Yajima, κ=+1)",
		ylims  = (1e-13, 10.0), legend = :outertopright,
		size   = (1100, 620),
		titlefont = font(11), guidefont = font(10), tickfont = font(9),
		legendfont = font(8),
	)
	# Reference O(τ^p)
	for (p, ls, lbl) in ((1, :dot, "O(τ¹)"), (2, :dot, "O(τ²)"),
	                     (4, :dash, "O(τ⁴)"), (6, :dashdot, "O(τ⁶)"),
	                     (8, :dashdotdot, "O(τ⁸)"))
		ys = (1.0 ./ NS_CONV) .^ p
		ys ./= ys[1] / 1e-1
		mask = (ys .>= 1e-13) .& (ys .<= 10.0)
		any(mask) && plot!(plt, NS_CONV[mask], ys[mask];
			color = :gray, linestyle = ls, label = lbl, linewidth = 1)
	end

	# Линии для каждой конфигурации
	colors = Dict(:AL => :red, :Pade4 => :royalblue, :Pade3 => :darkorange, :Cayley => :seagreen)
	markers = Dict(0 => :square, 1 => :circle, 2 => :diamond, 3 => :utriangle)
	linestyles = Dict(0 => :solid, 1 => :solid, 2 => :solid, 3 => :solid)
	for method in (:AL, :Pade4, :Pade3, :Cayley)
		ks = sort(unique([k for (m, k, N) in keys(results) if m == method]))
		for k in ks
			ys = Float64[]; xs = Int[]
			for N in NS_CONV
				if haskey(results, (method, k, N))
					v = results[(method, k, N)]
					if isfinite(v) && v > 0
						push!(xs, N); push!(ys, v)
					end
				end
			end
			isempty(xs) && continue
			lbl = "$(method) k=$k"
			plot!(plt, xs, ys; color = colors[method],
				marker = markers[k], markersize = 5,
				linestyle = linestyles[k], linewidth = 2,
				label = lbl)
		end
	end
	return plt
end

function plot_timing(timing::Dict)
	plt = plot(;
		xscale = :log2, yscale = :log10, minorgrid = true,
		xlabel = "N", ylabel = "время (сек)",
		title  = "Время выполнения (Satsuma-Yajima, 1 поток)",
		legend = :outertopright,
		size   = (1100, 620),
		titlefont = font(11), guidefont = font(10), tickfont = font(9),
		legendfont = font(8),
	)
	# Reference N log²N
	xs_ref = NS_BENCH
	ys_ref = [N * log2(N)^2 for N in xs_ref]
	ys_ref ./= ys_ref[end] / maximum([t for ((m,k,N), t) in timing if N == xs_ref[end]])
	plot!(plt, xs_ref, ys_ref; color = :black, linestyle = :dot,
		label = "N log²N", linewidth = 1)

	colors = Dict(:AL => :red, :Pade4 => :royalblue, :Pade3 => :darkorange, :Cayley => :seagreen)
	markers = Dict(0 => :square, 1 => :circle, 2 => :diamond)

	for method in (:AL, :Pade4, :Pade3, :Cayley)
		ks = sort(unique([k for (m, k, N) in keys(timing) if m == method]))
		for k in ks
			xs = Int[]; ys = Float64[]
			for N in NS_BENCH
				if haskey(timing, (method, k, N))
					push!(xs, N); push!(ys, timing[(method, k, N)])
				end
			end
			isempty(xs) && continue
			lbl = "$(method) k=$k"
			plot!(plt, xs, ys; color = colors[method],
				marker = markers[k], markersize = 5, linewidth = 2,
				label = lbl)
		end
	end
	return plt
end

function write_constants_csv(consts::Dict, path::String)
	open(path, "w") do io
		println(io, "method,k_levels,p_local,C_const_N_log2N,units=sec_per_N_log2N")
		for ((m, k), c) in sort(collect(consts); by = x -> (string(x[1][1]), x[1][2]))
			println(io, "$m,$k,$(P_LOCAL[m]),$(@sprintf("%.6e", c))")
		end
	end
	@info "Saved CSV: $path"
end

# ----------------------------------------------------------------------------
# 12.  Основной runner
# ----------------------------------------------------------------------------
function main()
	println("Прогрев Julia (компиляция)...")
	warmup!()

	t_global = time()
	conv_results = run_convergence_study()
	timing, memory = run_benchmark_study()
	t_global = time() - t_global

	# Графики
	out_dir = @__DIR__
	p_conv = plot_convergence(conv_results)
	p_time = plot_timing(timing)
	savefig(p_conv, joinpath(out_dir, "richardson_error_vs_N.png"))
	savefig(p_time, joinpath(out_dir, "richardson_time_vs_N.png"))
	@info "Saved plots: richardson_error_vs_N.png, richardson_time_vs_N.png"

	# Константы
	consts = extract_constants(timing)
	write_constants_csv(consts, joinpath(out_dir, "richardson_constants.csv"))

	# Текстовый отчёт
	open(joinpath(out_dir, "richardson_report.md"), "w") do io
		println(io, "# Отчёт: экстраполяция Ричардсона для FNFT-алгоритмов\n")
		println(io, "Полное время эксперимента: $(round(t_global/60, digits=1)) мин\n")

		println(io, "## 1. Константы C в T(N) ≈ C · N · log₂²(N)\n")
		println(io, "| метод | k_levels | p_local | C [сек] |")
		println(io, "|---|---|---|---|")
		for ((m, k), c) in sort(collect(consts); by = x -> (string(x[1][1]), x[1][2]))
			println(io, "| $m | $k | $(P_LOCAL[m]) | $(@sprintf("%.3e", c)) |")
		end

		println(io, "\n## 2. Сходимость error vs N (rel L2)\n")
		println(io, "| метод | R(k) | теорет. порядок |", join([" N=$N |" for N in NS_CONV]),
		            " emp. rate (последние 2) |")
		println(io, "|---|---|---|", join([":---|" for _ in NS_CONV]), "---|")
		for method in (:AL, :Pade4, :Pade3, :Cayley)
			ks = sort(unique([k for (m, k, N) in keys(conv_results) if m == method]))
			for k in ks
				row = "| $method | $k | O(τ$(P_LOCAL[method] * (k+1))) |"
				vals = Float64[]
				for N in NS_CONV
					v = get(conv_results, (method, k, N), NaN)
					row *= isfinite(v) ? " $(@sprintf("%.2e", v)) |" : " — |"
					push!(vals, v)
				end
				# Empirical rate на последних двух точках
				rate_str = "—"
				if length(vals) >= 2 && all(isfinite, vals[end-1:end]) && all(>(0), vals[end-1:end])
					rate_str = @sprintf("%.2f", log2(vals[end-1] / vals[end]))
				end
				row *= " $rate_str |"
				println(io, row)
			end
		end

		println(io, "\n## 3. Время выполнения (сек)\n")
		println(io, "| метод | R(k) |", join([" N=$N |" for N in NS_BENCH]))
		println(io, "|---|---|", join([":---|" for _ in NS_BENCH]))
		for method in (:AL, :Pade4, :Pade3, :Cayley)
			ks = sort(unique([k for (m, k, N) in keys(timing) if m == method]))
			for k in ks
				row = "| $method | $k |"
				for N in NS_BENCH
					v = get(timing, (method, k, N), NaN)
					row *= isfinite(v) ? " $(@sprintf("%.4f", v)) |" : " — |"
				end
				println(io, row)
			end
		end

		println(io, "\n## 4. Пиковая память (МБ)\n")
		println(io, "| метод | R(k) |", join([" N=$N |" for N in NS_BENCH]))
		println(io, "|---|---|", join([":---|" for _ in NS_BENCH]))
		for method in (:AL, :Pade4, :Pade3, :Cayley)
			ks = sort(unique([k for (m, k, N) in keys(memory) if m == method]))
			for k in ks
				row = "| $method | $k |"
				for N in NS_BENCH
					v = get(memory, (method, k, N), 0)
					row *= v > 0 ? " $(@sprintf("%.0f", v/1024^2)) |" : " — |"
				end
				println(io, row)
			end
		end
	end
	@info "Saved report: $(joinpath(out_dir, "richardson_report.md"))"
end

if abspath(PROGRAM_FILE) == @__FILE__
	main()
end
