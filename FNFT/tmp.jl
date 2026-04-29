include("include/fft_setup.jl")
include("include/Polynomials.jl")
include("include/S_matrix.jl")
using .Polynomials, .FFT_setup, Test, .SMatrix, FFTW

function preallocate_memory(M::Int32, T::Type{<:AbstractFloat})
	tmp_mat = S_matrix_empty_m_degree(M, T)
	# ---------------------------------------------------------------
	# compute the number of matrices at each level of the multiplication tree
	# example: for M=8, numbers_of_matrices_at_lvl = [8, 4, 2, 1]
	numbers_of_matrices_at_lvl = Vector{Int32}()
	n::Int32 = M
	while n > 1
		push!(numbers_of_matrices_at_lvl, n)
		n = (n+1) ÷ 2 # integer division with rounding up
	end
	push!(numbers_of_matrices_at_lvl, 1) # add the final size 1
	# ---------------------------------------------------------------
	# initialize buffer for Sₘ matrices
	buffer = Vector{Vector{S_matrix{T}}}(undef, length(numbers_of_matrices_at_lvl))
	for i in 1:length(numbers_of_matrices_at_lvl)
		level = Vector{S_matrix{T}}(undef, numbers_of_matrices_at_lvl[i])
		for k in 1:numbers_of_matrices_at_lvl[i]
			level[k] = S_matrix_empty_m_degree(numbers_of_matrices_at_lvl[end-i+1], T)
		end
		buffer[i] = level
	end
	return buffer, numbers_of_matrices_at_lvl, tmp_mat
end

function initialize_S_matrices!(signal::AbstractVector{Complex{T}}, ϵ::Float64, buffer::Vector{Vector{S_matrix{T}}}, κ::Int32) where {T <: AbstractFloat}
	M = length(signal)
	for i in 1:M
		# coeffs[3] is for z^2, coeffs[2] if for z^1, coeffs[1] is for z^0
		qₘ = signal[i]
		matrix_coef = 1 / sqrt(1 - κ * ϵ^2 * abs2(qₘ))
		buffer[1][i].a11.coeffs[3] = matrix_coef * 1.0
		buffer[1][i].a12.coeffs[2] = matrix_coef * ϵ * qₘ
		buffer[1][i].a21.coeffs[2] = matrix_coef * κ * (ϵ * conj(qₘ))
		buffer[1][i].a22.coeffs[1] = matrix_coef * 1.0
	end
end

# Implementation for computing S matrix
# Complexity: O(N log^2 N)
# is used for size of signal vector as a POW OF 2
function compute_S!(signal::AbstractVector{Complex{T}}, buffer::Vector{Vector{S_matrix{T}}},
	numbers_of_matrices_at_lvl::Vector{Int32}, tmp_mat::S_matrix{T}) where {T <: AbstractFloat}
	M = Int32(length(signal))
	# preallocate memory for fft
	ws = FFTWorkspace(T, 4 * M + 1)
	# multiplication
	for i in 2:length(numbers_of_matrices_at_lvl)
		# set the degree of the temporary polynomial for correct polynomial multiplication
		# mat_set_max_degree!(tmp_mat, Int32(2 * numbers_of_matrices_at_lvl[end-i+2]))
		# S(z) = Sₘ(z) * ... * S₁(z)
		for k in ((numbers_of_matrices_at_lvl[i-1]+1)÷2):-1:1
			SMatrix.matmul!(buffer[i][k], buffer[i-1][2*k], buffer[i-1][2*k-1], tmp_mat, ws)
		end
	end
end


# Chirp Z-Transform algorithm
function czt(coefs::AbstractVector{Complex{T}}, α::Complex{T}, c::Complex{T}, N::Int32) where {T <: AbstractFloat}
	M = length(coefs)
	y = zeros(Complex{T}, M)
	for n in 0:(M-1)
		y[n+1] = coefs[n+1] * α^(-n) * c^(-(n^2) / 2)
	end
	vlen = M + N - 1
	v = zeros(Complex{T}, vlen)
	for n in (-(M-1)):(N-1)
		v[n+M] = c^((n^2) / 2)
	end
	# FFT 
	L = nextprod([2], M + vlen - 1)
	y_pad = zeros(Complex{T}, L);
	y_pad[1:M] .= y
	v_pad = zeros(Complex{T}, L);
	v_pad[1:vlen] .= v
	conv = ifft(fft(y_pad) .* fft(v_pad))

	result = zeros(Complex{T}, N)
	for k in 0:(N-1)
		result[k+1] = c^(-(k^2) / 2) * conv[M+k]
	end
	return result
end

function polyval(coeffs::AbstractVector{Complex{T}}, z::Complex{T}) where T
	s = zero(Complex{T})
	for (i, c) in enumerate(coeffs)
		s += c * z^(i-1)
	end
	return s
end

@testset "czt correctness" begin
	T = Float64
	atol = 1e-12

	# 1. Сравнение с прямым вычислением для случайных параметров
	coefs = Complex{T}[randn()+randn()*im for _ in 1:7]
	M = length(coefs)
	α = 0.9 + 0.3im
	c = 0.7 + 0.2im
	N = 10

	res = czt(coefs, α, c, Int32(N))

	# Прямое вычисление: z_k = α * c^k, polyval(coefs, z_k^{-1})? В формуле CZT X_k = Σ x_n (α c^k)^{-n} = polyval(coefs, (α c^k)^{-1}). Проверим.
	for k in 0:(N-1)
		z = α * c^k
		expected = polyval(coefs, inv(z))   # потому что (α c^k)^{-n} = (z^{-1})^n
		@test isapprox(res[k+1], expected, atol = atol)
	end

	# 2. Проверка на нулевом полиноме
	zero_coefs = zeros(Complex{T}, 4)
	res_zero = czt(zero_coefs, α, c, Int32(5))
	@test all(isapprox.(res_zero, 0.0, atol = atol))

	# 3. Специальный случай: α=1, c=1 (все точки z=1)
	coefs3 = Complex{T}[1.0, 2.0, 3.0]
	res3 = czt(coefs3, 1.0+0.0im, 1.0+0.0im, Int32(4))
	expected_sum = sum(coefs3)
	for val in res3
		@test val ≈ expected_sum
	end

	# 4. Граничный случай M=1, N=1
	res4 = czt(Complex{T}[5.0+3.0im], 1.0+0.0im, 1.0+0.0im, Int32(1))
	@test res4[1] ≈ 5.0+3.0im

	# 5. Сравнение с обычным БПФ (α=1, c=exp(2π*i/N)) – должно дать обычное ДПФ? Нет, CZT с такими параметрами даёт z_k = exp(2π*i*k/N), а формула X_k = Σ x_n (z_k)^{-n} – это обратное ДПФ (с точностью до множителя). Сравним с ifft, умноженным на M.
	M5 = 4
	coefs5 = randn(ComplexF64, M5)
	N5 = M5
	ω = exp(-2π*im/N5)   # стандартное прямое ДПФ
	# CZT с α=1, c=conj(ω) даст z_k = (conj(ω))^k = exp(2π*i*k/N5). Тогда X_k = Σ x_n (z_k)^{-n} = Σ x_n exp(-2π*i*k*n/N5) = прямое ДПФ? Проверим знаки.
	# Проще: возьмём c = exp(2π*i/N5) и α=1, тогда z_k = exp(2π*i*k/N5). Тогда X_k = Σ x_n (z_k)^{-n} = Σ x_n exp(-2π*i*k*n/N5) – это действительно прямое ДПФ. Сравним с fft(coefs5).
	c5 = exp(2π*im/N5)
	res5 = czt(ComplexF64.(coefs5), 1.0+0.0im, c5, Int32(N5))
	fft_coefs5 = fft(coefs5)
	for k in 1:N5
		@test res5[k] ≈ fft_coefs5[k]
	end
end
