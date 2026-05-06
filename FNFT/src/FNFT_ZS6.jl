"""
Неупругая дискретизация **Zakharov–Shabat** по **Medvedev–Chekhovskoy–Vaseva–Fedoruk**
(arXiv:2011.11380, §3–4): шаг **`ψ ↦ T ψ`** с **`T = c_n I + (s_n/λ) Z`**, где **`Z`** — **(65)–(67)** (или Cayley **(71)–(73)**), Padé — **(69)–(70)** / **(74)**.
Граничные условия на полусетке и извлечение **`ρ`** — §4, **(82)–(83)**.

Ядро — **`ZS_sixth_order`** (формулы §3 статьи).

**Сложность.** При **`N_ζ = length(signal)`** это **`Θ(N²)`** операций (прогонка Жоста по **`ζ`** и по шагам **`t`**). В **`FNFT.jl`** быстрота **`O(N log² N)`** опирается на то, что каждый AL-шаг даёт **полином в **`z = e^{iεζ}`**, дерево умножений с FFT-свёрткой и CZT. У Medvedev **`T_k(ζ)`** — не такой же объект в **`z`**: перенос «полином × дерево × FFT» без карты **`w`** из arXiv:2011.11380 ведёт к степеням **`O(N)`** и численному разрушению FFT-свёртки на эталонных примерах; быстрый глобальный NFT здесь требует отдельной реализации (**FES6_*** / базис по **`w`**).

Шестой порядок по **`τ`**; **`richardson=true`** часто портит **`ρ`** на полусетке §4 → по умолчанию **`richardson=false`**.
"""
module FNFT_ZS6

include(joinpath(@__DIR__, "ZS_sixth_order.jl"))
using .ZS_sixth_order

include(joinpath(@__DIR__, "ZS_fast_w.jl"))
using .ZS_fast_w

export compute_FNFT_ZS6, compute_NFT_ZS_medvedev2020

function linear_upsample_uniform(signal::AbstractVector{Complex{T}}, T₁::T, T₂::T, Nnew::Int) where {T <: AbstractFloat}
	Nold = length(signal)
	eps_old = (T₂ - T₁) / (Nold - 1)
	out = Vector{Complex{T}}(undef, Nnew)
	inv_nm1 = one(T) / T(Nnew - 1)
	@inbounds for it in 1:Nnew
		t = T₁ + T(it - 1) * (T₂ - T₁) * inv_nm1
		x = (t - T₁) / eps_old + one(T)
		j = clamp(floor(Int, x), 1, Nold - 1)
		g = clamp(T(x - j), zero(T), one(T))
		out[it] = (one(T) - g) * signal[j] + g * signal[j + 1]
	end
	return out
end

function convention_transform_kappa_minus_one!(ρ::AbstractVector{Complex{T}}) where {T <: AbstractFloat}
	N = length(ρ)
	@inbounds for i in 1:(N ÷ 2)
		j = N - i + 1
		ρ[i], ρ[j] = -conj(ρ[j]), -conj(ρ[i])
	end
	isodd(N) && (m = (N + 1) ÷ 2; ρ[m] = -conj(ρ[m]))
	return ρ
end

function nft_medvedev_once!(
	ρ::AbstractVector{Complex{T}},
	signal::AbstractVector{Complex{T}},
	T₁::T,
	T₂::T,
	ζ_vals::AbstractVector{Complex{T}},
	κ::Int,
	Mζ::Int;
	scheme::Symbol = :exp_pade4,
	h::T = T(15),
	dleaf::Int = 16,
	den_deg::Int = 8,
	deg_cap::Int = 2048,
) where {T <: AbstractFloat}
	length(ρ) == length(ζ_vals) == Mζ || throw(DimensionMismatch("ρ, ζ_vals, Mζ"))
	Nsig = length(signal)
	Nsig > 1 || throw(ArgumentError("signal must have length ≥ 2"))
	τ = (T₂ - T₁) / T(Nsig - 1)
	fast_scatter_w(
		ρ, ζ_vals, signal, T₁, T₂, τ, κ;
		h = h,
		dleaf = dleaf,
		den_deg = den_deg,
		deg_cap = deg_cap,
		scheme = scheme,
		zs_transition_matrix_fn = zs_transition_matrix,
	)
	return ρ
end

"""
    compute_FNFT_ZS6(signal, T₁, T₂, ζ₁, ζ₂, Δζ, κ; kwargs...)

Возвращает **`ρ`, `ζ_vals`**. Параметры **`scheme`**, **`richardson`**, **`interp`** — как в прежнем API (`interp` игнорируется).
"""
function compute_FNFT_ZS6(
	signal::AbstractVector{Complex{T}}, T₁::T, T₂::T, ζ₁::Complex{T}, _ζ₂::Complex{T}, Δζ::Complex{T}, κ::Signed;
	interp::Symbol = :fft,
	richardson::Bool = false,
	scheme::Symbol = :exp_pade4,
	h::T = T(15),
	dleaf::Int = 16,
	den_deg::Int = 8,
	deg_cap::Int = 2048,
) where {T <: AbstractFloat}
	interp === :linear || interp === :fft || throw(ArgumentError("interp must be :linear or :fft (ignored)"))
	Mζ = length(signal)
	Mζ > 1 || throw(ArgumentError("signal must have length ≥ 2"))
	ζ_vals = ζ₁ .+ (0:(Mζ - 1)) .* Δζ
	κi = Int(κ)
	if !richardson
		ρ = Vector{Complex{T}}(undef, Mζ)
		nft_medvedev_once!(ρ, signal, T₁, T₂, ζ_vals, κi, Mζ; scheme = scheme, h = h, dleaf = dleaf, den_deg = den_deg, deg_cap = deg_cap)
	else
		Mfine = 2 * Mζ - 1
		sig_fine = linear_upsample_uniform(signal, T₁, T₂, Mfine)
		ρ_c = Vector{Complex{T}}(undef, Mζ)
		ρ_f = Vector{Complex{T}}(undef, Mζ)
		nft_medvedev_once!(ρ_c, signal, T₁, T₂, ζ_vals, κi, Mζ; scheme = scheme, h = h, dleaf = dleaf, den_deg = den_deg, deg_cap = deg_cap)
		nft_medvedev_once!(ρ_f, sig_fine, T₁, T₂, ζ_vals, κi, Mζ; scheme = scheme, h = h, dleaf = dleaf, den_deg = den_deg, deg_cap = deg_cap)
		ρ = Vector{Complex{T}}(undef, Mζ)
		@inbounds for i in eachindex(ρ)
			ρ[i] = 2 * ρ_f[i] - ρ_c[i]
		end
	end
	κi == -1 && convention_transform_kappa_minus_one!(ρ)
	return ρ, ζ_vals
end

const compute_NFT_ZS_medvedev2020 = compute_FNFT_ZS6

end # module FNFT_ZS6
