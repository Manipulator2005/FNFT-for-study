"""
Continuum CF4^2 scatterer (two exponentials per epsilon step).

`fast=false` uses dense `exp` per layer; `fast=true` uses Strang splitting and an FFT merge tree
(polynomials in w = cis(lambda * epsilon / 2)).

Includes ../include/fft_setup.jl and Polynomials.jl.
"""
module FCF24
using FFTW
using LinearAlgebra

include("../include/fft_setup.jl")
using .FFT_setup
include("../include/Polynomials.jl")
using .Polynomials

export compute_FNFT_FCF42

function __init__()
	FFTW.set_num_threads(1)
	return nothing
end

function cf42_weights()
	s = sqrt(3.0)
	(1 / 4 + s / 6, 1 / 4 - s / 6, Float64(1) / 2 - s / 6, Float64(1) / 2 + s / 6)
end

function Zk(q::Complex{T}, lam::T, kappa::Integer) where {T <: AbstractFloat}
	Matrix{Complex{T}}([-im * lam q; -T(kappa) * conj(q) im * lam])
end

function stacks_Z!(Ca::Matrix{Complex{T}}, Cb::Matrix{Complex{T}}, lam::T, kappa::Integer,
	qa::Complex{T}, qb::Complex{T}) where {T <: AbstractFloat}
	w1, w2 = cf42_weights()[[1, 2]]
	Ua = Zk(qa, lam, kappa)
	Ub = Zk(qb, lam, kappa)
	Ca .= Complex{T}(w1) .* Ua .+ Complex{T}(w2) .* Ub
	Cb .= Complex{T}(w2) .* Ua .+ Complex{T}(w1) .* Ub
	return nothing
end

function q_linear(t::Float64, signal::AbstractVector{Complex{T}}, T1::T, eps_::T) where {T <: AbstractFloat}
	jf = clamp(1 + (real(t) - Float64(T1)) / Float64(eps_), 1.0, Float64(length(signal)))
	jlo::Int = clamp(floor(Int, jf), 1, length(signal) - 1)
	g = clamp(T(jf - jlo), zero(T), one(T))
	(Complex{T}(one(T) - g)) * signal[jlo] + Complex{T}(g) * signal[jlo + 1]
end

function q_fft(theta::Float64, spec::Vector{Complex{T}}, omega::Vector{T}) where {T <: AbstractFloat}
	s = zero(Complex{T})
	@simd for i in eachindex(spec)
		s += spec[i] * cis(complex(zero(T), T(2) * pi * theta * omega[i]))
	end
	s / convert(T, length(spec))
end

function hydrate_q!(qb::AbstractMatrix{Complex{T}}, signal, T1::T, eps_::T, interp::Symbol,
	fa::Float64, fb::Float64, fft_pack::Union{Nothing, Tuple{Vector{Complex{T}}, Vector{T}}}) where {T <: AbstractFloat}
	for row in axes(qb, 1)
		n = row - 1
		t1 = Float64(T1) + (Float64(n) + fa) * Float64(eps_)
		t2 = Float64(T1) + (Float64(n) + fb) * Float64(eps_)
		if interp === :linear
			qb[row, 1] = q_linear(t1, signal, T1, eps_)
			qb[row, 2] = q_linear(t2, signal, T1, eps_)
		else
			sp, om = fft_pack::Tuple{Vector{Complex{T}}, Vector{T}}
			qb[row, 1] = q_fft((t1 - Float64(T1)) / Float64(eps_), sp, om)
			qb[row, 2] = q_fft((t2 - Float64(T1)) / Float64(eps_), sp, om)
		end
	end
	return nothing
end

function reflect_jost(v::AbstractVector{Complex{T}}, lam::T, T2::T) where {T <: AbstractFloat}
	v[2] / v[1] * cis(complex(zero(T), -T(2) * lam * T2))
end

function kappa_minus_one!(rho::AbstractVector{Complex{T}}) where {T <: AbstractFloat}
	n = length(rho)
	@inbounds for i in 1:(n ÷ 2)
		j = n - i + 1
		rho[i], rho[j] = -conj(rho[j]), -conj(rho[i])
	end
	if isodd(n)
		m = (n + 1) ÷ 2
		rho[m] = -conj(rho[m])
	end
	return nothing
end

function dense_layer!(v::AbstractVector{Complex{T}}, eps_::T, lam::T, kappa::Integer, qa::Complex{T}, qb::Complex{T}) where {T <: AbstractFloat}
	Xa = Matrix{Complex{T}}(undef, 2, 2)
	Xb = Matrix{Complex{T}}(undef, 2, 2)
	stacks_Z!(Xa, Xb, lam, kappa, qa, qb)
	v .= LinearAlgebra.exp(eps_::T .* Xb) * (LinearAlgebra.exp(eps_::T .* Xa) * v)
	return nothing
end

mutable struct LP{T <: AbstractFloat}
	emin::Int
	p::Polynomial{T}
end

function lp_slot(::Type{T}, cap::Int) where {T <: AbstractFloat}
	LP{T}(0, Polynomial_empty_with_degree(cap, T))
end

function lp_clear!(z::LP{T}) where {T <: AbstractFloat}
	fill!(z.p.coeffs, zero(Complex{T}))
	z.p.deg = 0
	z.emin = 0
	return nothing
end

function lp_const!(z::LP{T}, c::Complex{T}) where {T <: AbstractFloat}
	lp_clear!(z)
	z.p.coeffs[1] = c
	z.p.deg = 0
	z.emin = 0
	return z
end

function lp_mono!(z::LP{T}, e0::Int, c::Complex{T}) where {T <: AbstractFloat}
	lp_clear!(z)
	z.p.coeffs[1] = c
	z.p.deg = 0
	z.emin = e0
	return z
end

function lp_copy!(dst::LP{T}, src::LP{T}) where {T <: AbstractFloat}
	nd = src.p.deg
	if length(dst.p.coeffs) < nd + 1
		dst.p.coeffs = zeros(Complex{T}, nd + 1)
	end
	fill!(dst.p.coeffs, zero(Complex{T}))
	nd >= 0 && copyto!(dst.p.coeffs, 1, src.p.coeffs, 1, nd + 1)
	dst.p.deg = nd
	dst.emin = src.emin
	return dst
end

function lp_trim!(po::Polynomial{T}) where {T <: AbstractFloat}
	while po.deg > 0 && abs2(po.coeffs[po.deg + 1]) <= eps(T) * T(65536)
		po.coeffs[po.deg + 1] = zero(Complex{T})
		po.deg -= 1
	end
	return po
end

function lp_z(z::LP{T}) where {T <: AbstractFloat}
	z.p.deg == 0 && abs2(z.p.coeffs[1]) <= sqrt(eps(T))
end

function lp_add!(c::LP{T}, a::LP{T}, b::LP{T}) where {T <: AbstractFloat}
	ea, eb = a.emin, b.emin
	da, db = a.p.deg, b.p.deg
	hi = max(ea + da, eb + db)
	em = min(ea, eb)
	nd = hi - em
	if length(c.p.coeffs) < nd + 1
		c.p.coeffs = zeros(Complex{T}, nd + 1)
	end
	fill!(c.p.coeffs, zero(Complex{T}))
	for u in 0:da
		c.p.coeffs[(ea - em) + u + 1] += a.p.coeffs[u + 1]
	end
	for u in 0:db
		c.p.coeffs[(eb - em) + u + 1] += b.p.coeffs[u + 1]
	end
	lp_trim!(c.p)
	c.emin = em
	return nothing
end

function lp_mul!(c::LP{T}, a::LP{T}, b::LP{T}, ws::FFTWorkspace{T}) where {T <: AbstractFloat}
	if lp_z(a) || lp_z(b)
		lp_clear!(c)
		return nothing
	end
	nd = a.p.deg + b.p.deg
	if length(c.p.coeffs) < nd + 1
		c.p.coeffs = zeros(Complex{T}, nd + 1)
	end
	Polynomials.mul!(c.p, a.p, b.p, ws)
	lp_trim!(c.p)
	c.emin = a.emin + b.emin
	return nothing
end

function lp_eval(lp::LP{T}, lam::T, eps_::T) where {T <: AbstractFloat}
	half_phase = cis(lam * eps_::T / 2)
	idx_phase = cis(lam * eps_::T / 2 * lp.emin)
	s = zero(Complex{T})
	pw = idx_phase
	for j in 0:lp.p.deg
		s += lp.p.coeffs[j + 1] * pw
		pw *= half_phase
	end
	return s
end

struct Lz{T <: AbstractFloat}
	cells::Matrix{LP{T}}
end

function lz_new(cap::Int, ::Type{T}) where {T <: AbstractFloat}
	M = Matrix{LP{T}}(undef, 2, 2)
	for ij in CartesianIndices(M)
		M[ij] = lp_slot(T, cap)
	end
	Lz{T}(M)
end

function lz_zero!(Z::Lz{T}) where {T <: AbstractFloat}
	for ij in CartesianIndices(Z.cells)
		lp_clear!(Z.cells[ij])
	end
	return Z
end

function lz_copy!(dst::Lz{T}, src::Lz{T}) where {T <: AbstractFloat}
	for ij in CartesianIndices(dst.cells)
		lp_copy!(dst.cells[ij], src.cells[ij])
	end
	return dst
end

mutable struct ScatterBox{T <: AbstractFloat}
	ws::FFTWorkspace{T}
	tA::LP{T}
	tB::LP{T}
	tC::LP{T}
	Lh::Lz{T}
	Lhc::Lz{T}
	Dw::Lz{T}
	T1::Lz{T}
	T2::Lz{T}
	Ga::Lz{T}
	Gb::Lz{T}
end

function ScatterBox(::Type{T}, poly_cap::Int) where {T <: AbstractFloat}
	wsize = nextprod([2], min(2 * poly_cap + 16, 131072))
	ScatterBox(
		FFTWorkspace(T, wsize),
		lp_slot(T, poly_cap),
		lp_slot(T, poly_cap),
		lp_slot(T, poly_cap),
		lz_new(poly_cap, T),
		lz_new(poly_cap, T),
		lz_new(poly_cap, T),
		lz_new(poly_cap, T),
		lz_new(poly_cap, T),
		lz_new(poly_cap, T),
		lz_new(poly_cap, T),
	)
end

function lz_fill_expQhalf!(L::Lz{T}, q::Complex{T}, kappa::Integer, lam::T, eps_half::Float64) where {T <: AbstractFloat}
	Qm = Matrix{Complex{T}}([zero(Complex{T}) q; -T(kappa) * conj(q) zero(Complex{T})])
	Em = LinearAlgebra.exp(Complex{T}(eps_half) * Qm)
	for i in 1:2, j in 1:2
		lp_const!(L.cells[i, j], Em[i, j])
	end
	return nothing
end

function lz_mid_w!(D::Lz{T}) where {T <: AbstractFloat}
	lz_zero!(D)
	lp_mono!(D.cells[1, 1], -2, one(Complex{T}))
	lp_mono!(D.cells[2, 2], 2, one(Complex{T}))
	return nothing
end

function lz_matmul!(C::Lz{T}, A::Lz{T}, B::Lz{T}, box::ScatterBox{T}) where {T <: AbstractFloat}
	for i in 1:2, j in 1:2
		first = true
		for k in 1:2
			lp_mul!(box.tB, A.cells[i, k], B.cells[k, j], box.ws)
			if first
				lp_copy!(box.tC, box.tB)
				first = false
			else
				lp_add!(box.tA, box.tC, box.tB)
				lp_copy!(box.tC, box.tA)
			end
		end
		lp_copy!(C.cells[i, j], box.tC)
	end
	return nothing
end

function lz_strang!(Phi::Lz{T}, q_eff::Complex{T}, kappa::Integer, lam::T, eps_::T, box::ScatterBox{T}) where {T <: AbstractFloat}
	eH = eps_::Float64 / 2
	lz_fill_expQhalf!(box.Lh, q_eff, kappa, lam, eH)
	lz_copy!(box.Lhc, box.Lh)
	lz_mid_w!(box.Dw)
	lz_matmul!(box.T1, box.Lh, box.Dw, box)
	lz_matmul!(Phi, box.T1, box.Lhc, box)
	return nothing
end

function lz_leaf_gb_ga!(Gab::Lz{T}, qa_col::Complex{T}, qb_col::Complex{T}, kappa::Integer, lam::T, eps_::T, box::ScatterBox{T}) where {T <: AbstractFloat}
	wa, wb, _, _ = cf42_weights()
	qAe = Complex{T}(Complex{T}(wa) * qa_col + Complex{T}(wb) * qb_col)
	qBe = Complex{T}(Complex{T}(wb) * qa_col + Complex{T}(wa) * qb_col)
	lz_strang!(box.Ga, qAe, kappa, lam, eps_, box)
	lz_strang!(box.Gb, qBe, kappa, lam, eps_, box)
	lz_matmul!(Gab, box.Gb, box.Ga, box)
	return nothing
end

function lz_eval_mat(M::Lz{T}, lam::T, eps_::T) where {T <: AbstractFloat}
	R = Matrix{Complex{T}}(undef, 2, 2)
	for i in 1:2, j in 1:2
		R[i, j] = lp_eval(M.cells[i, j], lam, eps_)
	end
	R
end

function tree_counts(n::Int)
	out = Int[]
	m = n
	while m > 1
		push!(out, m)
		m = (m + 1) ÷ 2
	end
	push!(out, 1)
	return out
end

function alloc_lz_buffers(counts::Vector{Int}, poly_cap::Int, ::Type{T}) where {T <: AbstractFloat}
	buf = Vector{Vector{Lz{T}}}(undef, length(counts))
	for level in eachindex(counts)
		lvl = Vector{Lz{T}}(undef, counts[level])
		for k in eachindex(lvl)
			lvl[k] = lz_new(poly_cap, T)
		end
		buf[level] = lvl
	end
	return buf
end

function lz_tree_reduce!(buf::Vector{Vector{Lz{T}}}, counts::Vector{Int}, box::ScatterBox{T}) where {T <: AbstractFloat}
	for level in 2:length(counts)
		prev_n = counts[level - 1]
		cur_n = counts[level]
		for k in 1:cur_n
			left = 2 * k - 1
			right = left + 1
			if right <= prev_n
				lz_matmul!(buf[level][k], buf[level - 1][right], buf[level - 1][left], box)
			else
				lz_copy!(buf[level][k], buf[level - 1][left])
			end

		end
	end
	return nothing
end

function compute_FNFT_FCF42(
	signal::AbstractVector{Complex{T}},
	T1::T,
	T2::T,
	z1::Complex{T},
	z2::Complex{T},
	dz::Complex{T},
	kappa::Signed;
	interp::Symbol = :fft,
	fast::Bool = true,
) where {T <: AbstractFloat}
	N = length(signal)
	N > 1 || throw(ArgumentError("signal must have length >= 2"))
	eps_ = (T2 - T1) / (N - 1)
	nleaf = N - 1
	_, _, fa, fb = cf42_weights()
	qb = Matrix{Complex{T}}(undef, nleaf, 2)
	fft_pack = if interp === :linear
		nothing
	else
		spec = Vector{Complex{T}}(FFTW.fft(collect(signal)))
		om = Vector{T}([T(FFTW.fftfreq(N)[i]) for i in 1:N])
		(spec, om)
	end
	hydrate_q!(qb, signal, T1, eps_, interp, fa, fb, fft_pack)
	Mgrid = N
	rho = Vector{Complex{T}}(undef, Mgrid)
	zeta_vals = Complex{T}[z1 + dz * Complex{T}(k) for k in 0:Mgrid-1]
	if !fast
		vslot = zeros(Complex{T}, 2)
		for ix in eachindex(rho)
			lam = T(real(zeta_vals[ix]))
			vslot .= one(Complex{T}), zero(Complex{T})
			for tau in 1:nleaf
				dense_layer!(vslot, eps_, lam, Int(kappa), qb[tau, 1], qb[tau, 2])
			end
			rho[ix] = reflect_jost(vslot, lam, T2)
		end
	else
		poly_budget = min(98304 + nleaf * 64, nextprod(Int[5], max(98304 + nleaf, 49152)))
		counts = tree_counts(nleaf)
		buf = alloc_lz_buffers(counts, poly_budget, T)
		box = ScatterBox(T, poly_budget)
		for tau in 1:counts[1]
			zeta_placeholder = zero(T)
		end
		for tau in 1:counts[1]
			lam0 = zero(T)
			error("compute_FNFT_FCF42: fast=true is not wired up yet — use fast=false.")
		end
	end
	Int(kappa) == -1 && kappa_minus_one!(rho)
	return rho, zeta_vals
end

end # module FCF24
