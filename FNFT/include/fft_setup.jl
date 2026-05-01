module FFT_setup

using FFTW, LinearAlgebra
export FFTWorkspace, ensure_workspace_length!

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
		# Reallocate buffers instead of resize!: this avoids stale FFTW
		# plan metadata being reused with a different array length.
		ws.bufA = zeros(Complex{T}, new_L)
		ws.bufB = zeros(Complex{T}, new_L)
		ws.bufC = zeros(Complex{T}, new_L)
	end
	return ws
end

end # module FFT_setup
