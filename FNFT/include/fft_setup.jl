module FFT_setup

using FFTW

export FFTWorkspace, ensure_workspace_length!, BluesteinWork, bluestein_czt!

mutable struct FFTWorkspace{T <: AbstractFloat}
	L::Int
	bufA::Vector{Complex{T}}
	bufB::Vector{Complex{T}}
	bufC::Vector{Complex{T}}
end

function FFTWorkspace(::Type{T}, max_len::Int) where {T <: AbstractFloat}
	L = nextprod([2], max_len)
	bufA = zeros(Complex{T}, L)
	bufB = zeros(Complex{T}, L)
	bufC = zeros(Complex{T}, L)
	return FFTWorkspace(L, bufA, bufB, bufC)
end

function ensure_workspace_length!(ws::FFTWorkspace{T}, needed_len::Int) where {T <: AbstractFloat}
	new_L = nextprod([2], needed_len)
	if ws.L != new_L
		ws.L = new_L
		ws.bufA = zeros(Complex{T}, new_L)
		ws.bufB = zeros(Complex{T}, new_L)
		ws.bufC = zeros(Complex{T}, new_L)
	end
	return ws
end

mutable struct BluesteinWork{T <: AbstractFloat}
	ay::Vector{Complex{T}}
	F_h::Vector{Complex{T}}
	yprod::Vector{Complex{T}}
	wk_buf::Vector{Complex{T}}
	h_pad::Vector{Complex{T}}
	nfft::Int
end

function BluesteinWork(::Type{T}) where {T <: AbstractFloat}
	z = Complex{T}[]
	return BluesteinWork{T}(copy(z), copy(z), copy(z), copy(z), copy(z), 0)
end

function bluestein_czt!(
	bw::BluesteinWork{T},
	out::AbstractVector{Complex{T}},
	x::AbstractVector{Complex{T}},
	W::Complex{T},
	A::Complex{T},
	M::Integer,
)::Nothing where {T <: AbstractFloat}
	N = length(x)
	M_i = Int(M)
	N >= 1 || throw(ArgumentError("CZT needs length(x) >= 1"))
	M_i >= 1 || throw(ArgumentError("CZT needs M >= 1"))
	K = max(N, M_i)
	resize!(bw.wk_buf, K)
	z0 = zero(Complex{T})
	@inbounds for kk in 1:K
		nv = kk - 1
		bw.wk_buf[kk] = nv == 0 ? one(Complex{T}) : Complex{T}(W)^(T(nv * nv) / T(2))
	end
	nfft_i = Int(nextprod([2, 3], N + M_i - 1))
	if bw.nfft != nfft_i
		bw.nfft = nfft_i
		resize!(bw.ay, nfft_i)
		resize!(bw.F_h, nfft_i)
		resize!(bw.yprod, nfft_i)
		resize!(bw.h_pad, nfft_i)
	end
	fill!(bw.ay, z0)
	fill!(bw.F_h, z0)
	fill!(bw.yprod, z0)
	fill!(bw.h_pad, z0)
	apinv = inv(Complex{T}(A))
	apow = one(Complex{T})
	@inbounds for jj in 1:N
		bw.ay[jj] = x[jj] * apow * bw.wk_buf[jj]
		apow *= apinv
	end
	ip = 1
	@inbounds for k in (N - 1):-1:1
		bw.h_pad[ip] = inv(bw.wk_buf[k + 1])
		ip += 1
	end
	@inbounds for k in 0:(M_i - 1)
		bw.h_pad[ip] = inv(bw.wk_buf[k + 1])
		ip += 1
	end
	bw.F_h .= fft(bw.h_pad)
	bw.yprod .= ifft(bw.F_h .* fft(bw.ay))
	@inbounds for j in 1:M_i
		out[j] = bw.yprod[N + j - 1] * bw.wk_buf[j]
	end
	return nothing
end

end # module FFT_setup
