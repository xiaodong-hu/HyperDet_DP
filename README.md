# HyperDet_DP
DP Algorithm for Combinatorial Hyperdeterminant

## Benchmark
Test for random complex tensor of dimension $d=4$ and order $n=9$ on my laptop 
```julia
julia> Anchored_HyperDeterminant.run_test()
  1.045 s (39 allocations: 61.16 MiB)
#= /home/hxd/Dropbox/Julia_Projects/GrothendieckUniverse/HyperDet_DP/src/anchored_hyperdet_generated.jl:590 =# @btime(compute_hyperdet($(Expr(:$, :hd)))) = -1.5186601356356803e8 - 2.2270682903794333e8im
T = reshape(0:0.1:1.5, ntuple((_->begin
                        #= /home/hxd/Dropbox/Julia_Projects/GrothendieckUniverse/HyperDet_DP/src/anchored_hyperdet_generated.jl:595 =#
                        n
                    end), m)) |> collect = [0.0 0.2; 0.1 0.3;;; 0.4 0.6; 0.5 0.7;;;; 0.8 1.0; 0.9 1.1;;; 1.2 1.4; 1.3 1.5]
res = compute_hyperdet(HyperDet(T)) = 2.7755575615628914e-17
```

The estimated operations (one multiply plus one add/sub into each $A_{\text{next}}$)
```math
\text{\# updates}[n,d] = \sum_{k=0}^{n-1} \binom{n}{k}^{d-1} (n-k)^{d-1}
```
For this test tensor, the number of updates reads $\approx0.539 \times 10^9$. So if each operation for `Float64` takes about 1ns, this implementation already touches the theoretical limit (double for `ComplexF64`).
