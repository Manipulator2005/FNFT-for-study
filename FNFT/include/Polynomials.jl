# Polynomials.jl
module Polynomials

using StaticArrays, FFTW

export PolynomialFixedSize, add!, mul!, set_degree!

mutable struct PolynomialFixedSize{T, N}
    coeffs::MVector{N, Complex{T}}
    deg::Int
end

# empty constructor
function PolynomialFixedSize{T, N}() where {T, N}
    data = MVector{N, Complex{T}}(zeros(Complex{T}, N))
    return PolynomialFixedSize{T, N}(data, -1)
end

function set_degree!(p::PolynomialFixedSize{T, N}, deg::Int) where {T, N}
    p.deg = deg
    return p
end

function scale!(scalar::Complex{T}, p::PolynomialFixedSize{T, N}) where {T, N}
    @inbounds for i in 1:p.deg+1
        p.coeffs[i] *= scalar
    end
    return p
end

function add!(C::PolynomialFixedSize{T, N},
              A::PolynomialFixedSize{T, N},
              B::PolynomialFixedSize{T, N}) where {T, N}
    C.deg = max(A.deg, B.deg)
    @inbounds for i in 1:C.deg+1
        C.coeffs[i] = A.coeffs[i] + B.coeffs[i]
    end
    return C
end

function mul!(C::PolynomialFixedSize{T, N},
              A::PolynomialFixedSize{T, N},
              B::PolynomialFixedSize{T, N}) where {T, N}
    prod_deg = A.deg + B.deg
    res_len = min(prod_deg + 1, N)
    C.deg = res_len - 1
    
    L = nextprod([2], prod_deg + 1)
    fftA = fft(A.coeffs, L)
    fftB = fft(B.coeffs, L)
    fftC = fftA .* fftB
    tmp = real(ifft(fftC))
    
    for i in 1:res_len
        C.coeffs[i] = tmp[i]
    end
    return C
end

end # module Polynomials