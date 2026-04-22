module SMatrix
include("Polynomials.jl")
using .Polynomials
export S_matrix, add!, mul!, scale!

# Matrix of polynomials:
# S = [a11  a12]
#     [a21  a22]
mutable struct S_matrix{T, N}
    a11::PolynomialFixedSize{T,N}
    a12::PolynomialFixedSize{T,N}
    a21::PolynomialFixedSize{T,N}
    a22::PolynomialFixedSize{T,N}
end

# Polynomial matrix constructor
S_matrix(a11, a12, a21, a22) = S_matrix(a11, a12, a21, a22)

# empty matrix
function S_matrix{T,N}() where {T,N}
    zero_poly = PolynomialFixedSize{T,N}()
    return S_matrix(zero_poly, zero_poly, zero_poly, zero_poly)
end

# In-place multiplication: C = A * B
function mul!(C::S_matrix{T,N}, A::S_matrix{T,N}, B::S_matrix{T,N},
              tmp::PolynomialFixedSize{T,N}) where {T,N}
    # C11 = A11*B11 + A12*B21
    mul!(tmp, A.a11, B.a11)
    mul!(C.a11, A.a12, B.a21)
    add!(C.a11, C.a11, tmp)

    # C12 = A11*B12 + A12*B22
    mul!(tmp, A.a11, B.a12)
    mul!(C.a12, A.a12, B.a22)
    add!(C.a12, C.a12, tmp)

    # C21 = A21*B11 + A22*B21
    mul!(tmp, A.a21, B.a11)
    mul!(C.a21, A.a22, B.a21)
    add!(C.a21, C.a21, tmp)

    # C22 = A21*B12 + A22*B22
    mul!(tmp, A.a21, B.a12)
    mul!(C.a22, A.a22, B.a22)
    add!(C.a22, C.a22, tmp)

    return C
end

end # module SMatrix