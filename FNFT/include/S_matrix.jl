module SMatrix
using ..Polynomials, ..FFT_setup
export S_matrix, S_matrix_empty_m_degree, mat_set_max_degree!, matmul!, copy_s_matrix!

# Matrix of polynomials:
# S = [a11  a12]
#     [a21  a22]
mutable struct S_matrix{T <: AbstractFloat}
	a11::Polynomial{T}
	a12::Polynomial{T}
	a21::Polynomial{T}
	a22::Polynomial{T}
end

# Polynomial matrix constructor
S_matrix(a11, a12, a21, a22) = S_matrix(a11, a12, a21, a22)

# empty matrix with preallocated polynomials of correct degrees
# an empty pattern for a result of multiplication of m Sₘ matrices
function S_matrix_empty_m_degree(m::Int, T::Type{<:AbstractFloat})
	zero_poly11 = Polynomial_empty_with_degree(Int(2*m), T)
	zero_poly12 = Polynomial_empty_with_degree(Int(2*m - 1), T)
	zero_poly21 = Polynomial_empty_with_degree(Int(2*m - 1), T)
	zero_poly22 = Polynomial_empty_with_degree(Int(2*m - 2), T)
	return S_matrix(zero_poly11, zero_poly12, zero_poly21, zero_poly22)
end

function mat_set_max_degree!(S::S_matrix{T}, deg::Int) where {T <: AbstractFloat}
	set_degree!(S.a11, deg)
	set_degree!(S.a12, Int(deg - 1))
	set_degree!(S.a21, Int(deg - 1))
	set_degree!(S.a22, Int(deg - 2))
	return S
end

function copy_s_matrix!(dst::S_matrix{T}, src::S_matrix{T}) where {T <: AbstractFloat}
	copy_polynomial!(dst.a11, src.a11)
	copy_polynomial!(dst.a12, src.a12)
	copy_polynomial!(dst.a21, src.a21)
	copy_polynomial!(dst.a22, src.a22)
	return dst
end

# In-place multiplication: C = A * B
function matmul!(C::S_matrix{T}, A::S_matrix{T}, B::S_matrix{T},
	tmp_mat::S_matrix{T}, ws::FFTWorkspace{T}) where {T <: AbstractFloat}

	tmp_mat.a11.deg = A.a11.deg + B.a11.deg
	tmp_mat.a12.deg = A.a11.deg + B.a12.deg
	tmp_mat.a21.deg = A.a21.deg + B.a11.deg
	tmp_mat.a22.deg = A.a21.deg + B.a12.deg
	# C11 = A11*B11 + A12*B21
	mul!(tmp_mat.a11, A.a11, B.a11, ws)
	mul!(C.a11, A.a12, B.a21, ws)
	add!(C.a11, C.a11, tmp_mat.a11)

	# C12 = A11*B12 + A12*B22
	mul!(tmp_mat.a12, A.a11, B.a12, ws)
	mul!(C.a12, A.a12, B.a22, ws)
	add!(C.a12, C.a12, tmp_mat.a12)

	# C21 = A21*B11 + A22*B21
	mul!(tmp_mat.a21, A.a21, B.a11, ws)
	mul!(C.a21, A.a22, B.a21, ws)
	add!(C.a21, C.a21, tmp_mat.a21)

	# C22 = A21*B12 + A22*B22
	mul!(tmp_mat.a22, A.a21, B.a12, ws)
	mul!(C.a22, A.a22, B.a22, ws)
	add!(C.a22, C.a22, tmp_mat.a22)

	return C
end

end # module SMatrix
