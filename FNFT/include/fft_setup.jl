module FFT_setup

using FFTW, LinearAlgebra
export FFTWorkspace

struct FFTWorkspace{T <: AbstractFloat}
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

end # module FFT_setup
