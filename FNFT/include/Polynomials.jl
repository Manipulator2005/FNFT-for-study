module Polynomials
using FFTW, ..FFT_setup

export Polynomial, add!, mul!, set_degree!, Polynomial_empty_with_degree, copy_polynomial!, czt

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
    need = max(A.deg, B.deg) + 1
    if need > 0 && length(C.coeffs) < need
        oldlen = length(C.coeffs)
        resize!(C.coeffs, need)
        fill!(view(C.coeffs, (oldlen + 1):need), zero(Complex{T}))
    end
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
	res_len = prod_deg + 1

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

function copy_polynomial!(dst::Polynomial{T}, src::Polynomial{T}) where {T <: AbstractFloat}
	dst.deg = src.deg
	@inbounds copyto!(dst.coeffs, 1, src.coeffs, 1, src.deg + 1)
	return dst
end

# Chirp Z-Transform algorithm
function czt(coefs::AbstractVector{Complex{T}}, α::Complex{T}, c::Complex{T}, N::Int) where {T <: AbstractFloat}
	M = length(coefs)
	if M == 0 || N <= 0
		return Complex{T}[]
	end

	max_abs_n = max(M - 1, N - 1)
	chirp = Vector{Complex{T}}(undef, max_abs_n + 1)
	chirp[1] = one(Complex{T})
	if max_abs_n > 0
		c_half = sqrt(c)
		c_pow_n = one(Complex{T})
		g = one(Complex{T})
		@inbounds for n in 0:(max_abs_n - 1)
			g *= c_half * c_pow_n
			chirp[n + 2] = g
			c_pow_n *= c
		end
	end

	y = Vector{Complex{T}}(undef, M)
	alpha_inv = inv(α)
	alpha_inv_pow = one(Complex{T})
	@inbounds for n in 0:(M - 1)
		y[n + 1] = coefs[n + 1] * alpha_inv_pow / chirp[n + 1]
		alpha_inv_pow *= alpha_inv
	end

	vlen = M + N - 1
	v = Vector{Complex{T}}(undef, vlen)
	@inbounds for n in (-(M - 1)):(N - 1)
		v[n + M] = chirp[abs(n) + 1]
	end

	# FFT
	L = nextprod([2], M + vlen - 1)
	y_pad = zeros(Complex{T}, L)
	y_pad[1:M] .= y
	v_pad = zeros(Complex{T}, L)
	v_pad[1:vlen] .= v

	fft!(y_pad)
	fft!(v_pad)
	@inbounds for i in 1:L
		y_pad[i] *= v_pad[i]
	end
	ifft!(y_pad)

	result = zeros(Complex{T}, N)
	@inbounds for k in 0:(N - 1)
		result[k + 1] = y_pad[M + k] / chirp[k + 1]
	end
	return result
end

end # module Polynomials
