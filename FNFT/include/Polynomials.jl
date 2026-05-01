module Polynomials
using FFTW, ..FFT_setup

export Polynomial, add!, mul!, set_degree!, Polynomial_empty_with_degree

mutable struct Polynomial{T <: AbstractFloat}
	coeffs::Vector{Complex{T}}
	deg::Int32 # NOTE: length(coeffs) = deg + 1
end

# Polynomial constructor
Polynomial(coeffs, deg) = Polynomial(coeffs, deg)

# empty constructor with preallocated coefficients
function Polynomial_empty_with_degree(deg::Int32, T::Type{<:AbstractFloat})
	data = zeros(Complex{T}, deg + 1) # initialize to zero
	return Polynomial{T}(data, deg)
end

function set_degree!(p::Polynomial{T}, deg::Int32) where {T <: AbstractFloat}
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
    # Компенсационное суммирование для общей части
    @inbounds for i in 1:(min_deg+1)
        x = A.coeffs[i]
        y = B.coeffs[i]
        sum_hi = x + y
        # Оцениваем ошибку округления (упорядочиваем по модулю)
        if abs(x) > abs(y)
            err = (sum_hi - x) - y
        else
            err = (sum_hi - y) - x
        end
        C.coeffs[i] = sum_hi + err   # добавляем скомпенсированную ошибку
    end
    # Хвост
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
	prod_deg = A.deg + B.deg
	res_len = min(prod_deg + 1, length(C.coeffs))

	L = ws.L

	# Clear only the buffers we're reading from
	fill!(ws.bufA, zero(Complex{T}))
	fill!(ws.bufB, zero(Complex{T}))
	fill!(ws.bufC, zero(Complex{T}))

	copyto!(ws.bufA, 1, A.coeffs, 1, A.deg + 1)
	copyto!(ws.bufB, 1, B.coeffs, 1, B.deg + 1)

	fft!(ws.bufA)
	fft!(ws.bufB)

	@inbounds for i in 1:L
		ws.bufC[i] = ws.bufA[i] * ws.bufB[i]
	end

	ifft!(ws.bufC)

	@inbounds for i in 1:res_len
		C.coeffs[i] = ws.bufC[i]
	end

	actual_deg = res_len - 1
	while actual_deg >= 0 && C.coeffs[actual_deg+1] == zero(Complex{T})
		actual_deg -= 1
	end
	C.deg = actual_deg

	return C
end

end # module Polynomials
