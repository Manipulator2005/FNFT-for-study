module SMatrix
using ..Polynomials, ..FFT_setup
using AbstractFFTs, FFTW, GenericFFT

export S_matrix, S_matrix_empty_m_degree, mat_set_max_degree!, matmul!, copy_s_matrix!,
       SMatrixFFTWorkspace, ensure_smfftws_length!, matmul_smart!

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

# In-place multiplication: C = A * B (классический «non-batched» путь, используется
# для маленьких матриц, где direct-convolution в `Polynomials.mul!` обгоняет FFT).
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

# ────────────────────────────────────────────────────────────────────────────
# Batched FFT matmul: 8 FFT(A.aij, B.aij) + 4 IFFT(C.aij) = 12 FFT-операций
# вместо 24 (как в `matmul!`): каждая компонента A и B FFT-ится один раз,
# аккумуляция в frequency-domain, IFFT каждой C.aij — один раз. Заметный
# выигрыш для крупных полиномов (≥ верхних 3-х уровней FFT-дерева).
# ────────────────────────────────────────────────────────────────────────────

mutable struct SMatrixFFTWorkspace{T <: AbstractFloat}
	L::Int
	# 4 буфера для FFT(A.aij) — порядок: [a11, a12, a21, a22]
	fA::Vector{Vector{Complex{T}}}
	fB::Vector{Vector{Complex{T}}}
	fC::Vector{Vector{Complex{T}}}
	pA::Vector{AbstractFFTs.Plan{Complex{T}}}
	pB::Vector{AbstractFFTs.Plan{Complex{T}}}
	pCi::Vector{AbstractFFTs.Plan{Complex{T}}}
end

function _make_smfft_plans!(bufs::Vector{Vector{Complex{T}}}, inverse::Bool) where {T <: AbstractFloat}
	n = length(bufs)
	out = Vector{AbstractFFTs.Plan{Complex{T}}}(undef, n)
	for i in 1:n
		if T === Float32 || T === Float64
			out[i] = inverse ? plan_ifft!(bufs[i]; flags = FFTW.ESTIMATE) :
			                   plan_fft!(bufs[i]; flags = FFTW.ESTIMATE)
		else
			out[i] = inverse ? plan_ifft!(bufs[i]) : plan_fft!(bufs[i])
		end
	end
	return out
end

function SMatrixFFTWorkspace(::Type{T}, L_init::Int = 1) where {T <: AbstractFloat}
	FFT_setup.set_default_fft_threads!()
	L = nextprod([2], max(L_init, 1))
	fA = [zeros(Complex{T}, L) for _ in 1:4]
	fB = [zeros(Complex{T}, L) for _ in 1:4]
	fC = [zeros(Complex{T}, L) for _ in 1:4]
	pA  = _make_smfft_plans!(fA, false)
	pB  = _make_smfft_plans!(fB, false)
	pCi = _make_smfft_plans!(fC, true)
	return SMatrixFFTWorkspace{T}(L, fA, fB, fC, pA, pB, pCi)
end

function ensure_smfftws_length!(sws::SMatrixFFTWorkspace{T}, needed_len::Int) where {T <: AbstractFloat}
	new_L = nextprod([2], max(needed_len, 1))
	if new_L > sws.L
		sws.L = new_L
		sws.fA = [zeros(Complex{T}, new_L) for _ in 1:4]
		sws.fB = [zeros(Complex{T}, new_L) for _ in 1:4]
		sws.fC = [zeros(Complex{T}, new_L) for _ in 1:4]
		sws.pA  = _make_smfft_plans!(sws.fA, false)
		sws.pB  = _make_smfft_plans!(sws.fB, false)
		sws.pCi = _make_smfft_plans!(sws.fC, true)
	end
	return sws
end

# Порог переключения: если суммарный размер слишком мал, direct convolution
# в `Polynomials.mul!` (через `matmul!`) быстрее, чем 12 FFT-ов одинаковой длины.
# Эмпирически 2m+1 ≤ 48 (то есть лист и второй уровень дерева) → классический.
const _BATCH_THRESHOLD = 64  # длина (deg+1) одной компоненты A или B

@inline function matmul_batched!(C::S_matrix{T}, A::S_matrix{T}, B::S_matrix{T},
                                 sws::SMatrixFFTWorkspace{T}) where {T <: AbstractFloat}
	lenA11 = A.a11.deg + 1; lenA12 = A.a12.deg + 1
	lenA21 = A.a21.deg + 1; lenA22 = A.a22.deg + 1
	lenB11 = B.a11.deg + 1; lenB12 = B.a12.deg + 1
	lenB21 = B.a21.deg + 1; lenB22 = B.a22.deg + 1

	res11 = max(lenA11 + lenB11, lenA12 + lenB21) - 1
	res12 = max(lenA11 + lenB12, lenA12 + lenB22) - 1
	res21 = max(lenA21 + lenB11, lenA22 + lenB21) - 1
	res22 = max(lenA21 + lenB12, lenA22 + lenB22) - 1
	L_need = max(res11, res12, res21, res22)
	ensure_smfftws_length!(sws, L_need)
	L = sws.L

	# 1. FFT всех 4-х компонент A
	@inbounds begin
		_load_and_fft!(sws.fA[1], A.a11, lenA11, L); sws.pA[1] * sws.fA[1]
		_load_and_fft!(sws.fA[2], A.a12, lenA12, L); sws.pA[2] * sws.fA[2]
		_load_and_fft!(sws.fA[3], A.a21, lenA21, L); sws.pA[3] * sws.fA[3]
		_load_and_fft!(sws.fA[4], A.a22, lenA22, L); sws.pA[4] * sws.fA[4]
		# 2. FFT всех 4-х компонент B
		_load_and_fft!(sws.fB[1], B.a11, lenB11, L); sws.pB[1] * sws.fB[1]
		_load_and_fft!(sws.fB[2], B.a12, lenB12, L); sws.pB[2] * sws.fB[2]
		_load_and_fft!(sws.fB[3], B.a21, lenB21, L); sws.pB[3] * sws.fB[3]
		_load_and_fft!(sws.fB[4], B.a22, lenB22, L); sws.pB[4] * sws.fB[4]
	end

	fA11 = sws.fA[1]; fA12 = sws.fA[2]; fA21 = sws.fA[3]; fA22 = sws.fA[4]
	fB11 = sws.fB[1]; fB12 = sws.fB[2]; fB21 = sws.fB[3]; fB22 = sws.fB[4]
	fC11 = sws.fC[1]; fC12 = sws.fC[2]; fC21 = sws.fC[3]; fC22 = sws.fC[4]

	# 3. Спектральные произведения с аккумуляцией в C.aij
	@inbounds for i in 1:L
		a11 = fA11[i]; a12 = fA12[i]; a21 = fA21[i]; a22 = fA22[i]
		b11 = fB11[i]; b12 = fB12[i]; b21 = fB21[i]; b22 = fB22[i]
		fC11[i] = a11 * b11 + a12 * b21
		fC12[i] = a11 * b12 + a12 * b22
		fC21[i] = a21 * b11 + a22 * b21
		fC22[i] = a21 * b12 + a22 * b22
	end

	# 4. IFFT 4-х компонент C
	sws.pCi[1] * fC11
	sws.pCi[2] * fC12
	sws.pCi[3] * fC21
	sws.pCi[4] * fC22

	# 5. Копирование C.aij и установка степеней
	C.a11.deg = res11 - 1; _store_truncated!(C.a11, fC11, res11)
	C.a12.deg = res12 - 1; _store_truncated!(C.a12, fC12, res12)
	C.a21.deg = res21 - 1; _store_truncated!(C.a21, fC21, res21)
	C.a22.deg = res22 - 1; _store_truncated!(C.a22, fC22, res22)

	return C
end

@inline function _load_and_fft!(buf::Vector{Complex{T}}, p::Polynomial{T}, lenp::Int, L::Int) where {T}
	# Padding до длины L и копирование коэффициентов
	if lenp < L
		fill!(view(buf, (lenp + 1):L), zero(Complex{T}))
	end
	copyto!(buf, 1, p.coeffs, 1, lenp)
	return buf
end

@inline function _store_truncated!(p::Polynomial{T}, buf::Vector{Complex{T}}, len::Int) where {T}
	@inbounds for i in 1:len
		p.coeffs[i] = buf[i]
	end
	return p
end

# Высокоуровневый matmul, выбирающий стратегию по размеру.
@inline function matmul_smart!(C::S_matrix{T}, A::S_matrix{T}, B::S_matrix{T},
                               tmp_mat::S_matrix{T}, ws::FFTWorkspace{T},
                               sws::SMatrixFFTWorkspace{T}) where {T <: AbstractFloat}
	max_lenA = max(A.a11.deg, A.a12.deg, A.a21.deg, A.a22.deg) + 1
	max_lenB = max(B.a11.deg, B.a12.deg, B.a21.deg, B.a22.deg) + 1
	if max_lenA <= _BATCH_THRESHOLD || max_lenB <= _BATCH_THRESHOLD
		# Маленькие полиномы — direct convolution path в Polynomials.mul!.
		matmul!(C, A, B, tmp_mat, ws)
	else
		matmul_batched!(C, A, B, sws)
	end
	return C
end

end # module SMatrix
