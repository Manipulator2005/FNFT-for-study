# S_matrix.jl
module SMatrix
include("Polynomials.jl")
using .Polynomials
export S_matrix, add!, mul!, scale!

# Matrix of polynomials:
# S = [a11  a12]
#     [a21  a22]
mutable struct S_matrix{T<:AbstractFloat}
    a11::Polynomial{T}
    a12::Polynomial{T}
    a21::Polynomial{T}
    a22::Polynomial{T}
end

# Polynomial matrix constructor
S_matrix(a11, a12, a21, a22) = S_matrix(a11, a12, a21, a22)

# empty matrix with preallocated polynomials of correct degrees
# an empty pattern for a result of multiplication of m Sₘ matrices
function S_matrix_empty_m_degree(m::Int32, T::Type{<:AbstractFloat})
     zero_poly11 = Polynomial_empty_with_degree(2*m, T)
     zero_poly12 = Polynomial_empty_with_degree(2*m - 1, T)
     zero_poly21 = Polynomial_empty_with_degree(2*m - 1, T)
     zero_poly22 = Polynomial_empty_with_degree(2*m - 2, T)
    return S_matrix(zero_poly11, zero_poly12, zero_poly21, zero_poly22)
end

function mat_set_max_degree!(S::S_matrix{T}, deg::Int32) where {T<:AbstractFloat}
    set_degree!(S.a11, deg)
    set_degree!(S.a12, deg - 1)
    set_degree!(S.a21, deg - 1)
    set_degree!(S.a22, deg - 2)
    return S
end

# In-place multiplication: C = A * B
function matmul!(C::S_matrix{T}, A::S_matrix{T}, B::S_matrix{T},
              tmp_mat::S_matrix{T}) where {T<:AbstractFloat}
    # C11 = A11*B11 + A12*B21
    mul!(tmp_mat.a11, A.a11, B.a11)
    mul!(C.a11, A.a12, B.a21)
    add!(C.a11, C.a11, tmp_mat.a11)

    # C12 = A11*B12 + A12*B22
    mul!(tmp_mat.a12, A.a11, B.a12)
    mul!(C.a12, A.a12, B.a22)
    add!(C.a12, C.a12, tmp_mat.a12)

    # C21 = A21*B11 + A22*B21
    mul!(tmp_mat.a21, A.a21, B.a11)
    mul!(C.a21, A.a22, B.a21)
    add!(C.a21, C.a21, tmp_mat.a21)

    # C22 = A21*B12 + A22*B22
    mul!(tmp_mat.a22, A.a21, B.a12)
    mul!(C.a22, A.a22, B.a22)
    add!(C.a22, C.a22, tmp_mat.a22)

    return C
end

end # module SMatrix