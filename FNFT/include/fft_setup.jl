module FFT_setup

using FFTW, AbstractFFTs, GenericFFT

export FFTWorkspace, ensure_workspace_length!, set_default_fft_threads!

# ──────────────────────────────────────────────────────────────────────────
# FFTW многопоточность отключена для этого пакета: бенчмарк показывает,
# что overhead 4-нитевого FFTW делает FFT длины < 16384 в 5-8 раз
# медленнее, чем однопоточный. В нашем FFT-дереве типичные длины на
# средних уровнях (256–4096) попадают именно в эту область, поэтому
# многопоточность приводит к замедлению. Для очень больших L (≥ 2¹⁸)
# многопоточный FFT даст 2–3× ускорение, но в текущем пайплайне такие
# вызовы единичны и не окупают замедления остальных уровней.
# Пользователь может включить вручную: `FFTW.set_num_threads(n)`.
# ──────────────────────────────────────────────────────────────────────────
const _FFT_THREADS_INIT = Ref(false)
function set_default_fft_threads!(n::Integer = 1)
	if !_FFT_THREADS_INIT[]
		FFTW.set_num_threads(max(1, Int(n)))
		_FFT_THREADS_INIT[] = true
	end
	return FFTW.get_num_threads()
end

# ──────────────────────────────────────────────────────────────────────────
# Кешируемое FFT-рабочее пространство: три буфера + три плана (по одному
# на каждый буфер: `plan_fft!` связан с конкретным массивом). Используется
# в `Polynomials.mul!` для in-place свёртки. При смене размера буферов
# (через `ensure_workspace_length!`) планы пересобираются.
# ──────────────────────────────────────────────────────────────────────────
mutable struct FFTWorkspace{T <: AbstractFloat}
	L::Int
	bufA::Vector{Complex{T}}
	bufB::Vector{Complex{T}}
	bufC::Vector{Complex{T}}
	# In-place forward / inverse plans, привязанные к bufA / bufB / bufC.
	# Тип хранится как `AbstractFFTs.Plan` (abstract) — конкретный тип
	# `FFTW.cFFTWPlan` или `AbstractFFTs.ScaledPlan` зависит от forward/inverse
	# и параметризован размером, поэтому фиксированное аннотирование избыточно.
	planA::AbstractFFTs.Plan{Complex{T}}
	planB::AbstractFFTs.Plan{Complex{T}}
	planC_inv::AbstractFFTs.Plan{Complex{T}}
end

function _make_plans(bufA::Vector{Complex{T}}, bufB::Vector{Complex{T}},
                     bufC::Vector{Complex{T}}) where {T <: AbstractFloat}
	# FFTW flags только для Float32/Float64; иначе GenericFFT / AbstractFFTs.
	if T === Float32 || T === Float64
		pA = plan_fft!(bufA; flags = FFTW.ESTIMATE)
		pB = plan_fft!(bufB; flags = FFTW.ESTIMATE)
		pCi = plan_ifft!(bufC; flags = FFTW.ESTIMATE)
	else
		pA = plan_fft!(bufA)
		pB = plan_fft!(bufB)
		pCi = plan_ifft!(bufC)
	end
	return pA, pB, pCi
end

function FFTWorkspace(::Type{T}, max_len::Int) where {T <: AbstractFloat}
	set_default_fft_threads!()
	L = nextprod([2], max(max_len, 1))
	bufA = zeros(Complex{T}, L)
	bufB = zeros(Complex{T}, L)
	bufC = zeros(Complex{T}, L)
	pA, pB, pCi = _make_plans(bufA, bufB, bufC)
	return FFTWorkspace{T}(L, bufA, bufB, bufC, pA, pB, pCi)
end

function ensure_workspace_length!(ws::FFTWorkspace{T}, needed_len::Int) where {T <: AbstractFloat}
	# Семантика «only grow»: переплан только при увеличении до ближайшего
	# `nextprod([2], …)`. При шаге `mul!` сосседние полиномы листового слоя
	# имеют близкие, но разные степени (4m, 4m−1, 4m−2 …), которые после
	# округления к степени двойки попадают в одно и то же `L`, поэтому
	# планы пересобираются не на каждом вызове, а лишь при переходе на
	# более крупный уровень FFT-дерева.
	new_L = nextprod([2], max(needed_len, 1))
	if new_L > ws.L
		ws.L = new_L
		ws.bufA = zeros(Complex{T}, new_L)
		ws.bufB = zeros(Complex{T}, new_L)
		ws.bufC = zeros(Complex{T}, new_L)
		ws.planA, ws.planB, ws.planC_inv = _make_plans(ws.bufA, ws.bufB, ws.bufC)
	end
	return ws
end

end # module FFT_setup
