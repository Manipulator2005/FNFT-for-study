module Polynomials

using StaticArrays, FFTW

export Polynomial, add!, mul!, set_degree!

mutable struct Polynomial{T<:AbstractFloat}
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

function set_degree!(p::Polynomial{T}, deg::Int32) where {T<:AbstractFloat}
    p.deg = deg
    return p
end

function scale!(scalar::Complex{T}, p::Polynomial{T}) where {T<:AbstractFloat}
    @inbounds for i in 1:p.deg+1
        p.coeffs[i] *= scalar
    end
    return p
end

function add!(C::Polynomial{T},
              A::Polynomial{T},
              B::Polynomial{T}) where {T<:AbstractFloat}
    C.deg = max(A.deg, B.deg)
    @inbounds for i in 1:min(A.deg, B.deg)+1
        C.coeffs[i] = A.coeffs[i] + B.coeffs[i]
    end
    if A.deg > B.deg
        @inbounds for i in B.deg+2:A.deg+1
            C.coeffs[i] = A.coeffs[i]
        end
    elseif B.deg > A.deg
        @inbounds for i in A.deg+2:B.deg+1
            C.coeffs[i] = B.coeffs[i]
        end
    end
    return C
end

function mul!(C::Polynomial{T},
              A::Polynomial{T},
              B::Polynomial{T}) where {T<:AbstractFloat}
    prod_deg = A.deg + B.deg
    res_len = min(prod_deg + 1, length(C.coeffs))
    C.deg = res_len - 1
    
    L = nextprod([2], prod_deg + 1)
    fftA = fft(A.coeffs, L)
    fftB = fft(B.coeffs, L)
    fftC = fftA .* fftB
    tmp = ifft(fftC)
    
    for i in 1:res_len
        C.coeffs[i] = tmp[i]
    end
    return C
end

end # module Polynomials