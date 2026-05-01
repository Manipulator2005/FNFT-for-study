module Polynomials
using FFTW, ..FFT_setup

export Polynomial, add!, mul!, set_degree!, Polynomial_empty_with_degree

mutable struct Polynomial{T <: AbstractFloat}
	coeffs::Vector{Complex{T}}
	deg::Int # NOTE: length(coeffs) = deg + 1
end

# Polynomial constructor
Polynomial(coeffs, deg) = Polynomial(coeffs, deg)

# empty constructor with preallocated coefficients
function Polynomial_empty_with_degree(deg::Int, T::Type{<:AbstractFloat})
	data = zeros(Complex{T}, deg + 1) # initialize to zero
	return Polynomial{T}(data, deg)
end

function set_degree!(p::Polynomial{T}, deg::Int) where {T <: AbstractFloat}
	p.deg = deg
	return p
end

function scale!(scalar::Complex{T}, p::Polynomial{T}) where {T <: AbstractFloat}
	@inbounds for i in 1:(p.deg+1)
		p.coeffs[i] *= scalar
	end
	return p
end

function add!(C::Polynomial{T}, A::Polynomial{T}, B::Polynomial{T}) where {T <: AbstractFloat}
    min_deg = min(A.deg, B.deg)
    @inbounds for i in 1:(min_deg+1)
        x = A.coeffs[i]
        y = B.coeffs[i]
        C.coeffs[i] = x + y
    end
    # Tail
    if A.deg > B.deg
        @inbounds for i in (B.deg+2):(A.deg+1)
            C.coeffs[i] = A.coeffs[i]
        end
    elseif B.deg > A.deg
        @inbounds for i in (A.deg+2):(B.deg+1)
            C.coeffs[i] = B.coeffs[i]
        end
    end
    C.deg = max(A.deg, B.deg)
    return C
end

function mul!(C::Polynomial{T}, A::Polynomial{T}, B::Polynomial{T}, ws::FFTWorkspace{T}) where {T <: AbstractFloat}
	lenA = A.deg + 1
	lenB = B.deg + 1
	prod_deg = A.deg + B.deg
	res_len = min(prod_deg + 1, length(C.coeffs))
	if res_len <= 0
		C.deg = -1
		return C
	end

	# For small sizes, direct convolution is faster than FFT and often more accurate.
	if lenA * lenB <= 4096
		fill!(view(C.coeffs, 1:res_len), zero(Complex{T}))
		@inbounds for j in 1:lenB
			bj = B.coeffs[j]
			max_i = min(lenA, res_len - j + 1)
			for i in 1:max_i
				C.coeffs[i + j - 1] += A.coeffs[i] * bj
			end
		end
		C.deg = res_len - 1
		return C
	end

	ensure_workspace_length!(ws, res_len)
	L = ws.L

	# Overwritten prefix does not need clearing; clear only stale tails.
	if lenA < L
		fill!(view(ws.bufA, (lenA + 1):L), zero(Complex{T}))
	end
	if lenB < L
		fill!(view(ws.bufB, (lenB + 1):L), zero(Complex{T}))
	end

	copyto!(ws.bufA, 1, A.coeffs, 1, lenA)
	copyto!(ws.bufB, 1, B.coeffs, 1, lenB)

	fft!(ws.bufA)
	fft!(ws.bufB)

	@inbounds for i in 1:L
		ws.bufC[i] = ws.bufA[i] * ws.bufB[i]
	end

	ifft!(ws.bufC)

	@inbounds for i in 1:res_len
		C.coeffs[i] = ws.bufC[i]
	end

	C.deg = res_len - 1

	return C
end

end # module Polynomials
