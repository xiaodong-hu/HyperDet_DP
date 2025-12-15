# HyperDet_DP
DP Algorithm for Combinatorial Hyperdeterminant

## Benchmark
Test for random complex tensor of dimension $d=4$ and order $n=9$ on my laptop 
```julia
julia> Anchored_HyperDeterminant.run_test()
  721.421 ms (36 allocations: 61.16 MiB)
#= /home/hxd/Dropbox/Julia_Projects/GrothendieckUniverse/HyperDet_DP/src/anchored_hyperdet_generated.jl:707 =# @btime(compute_hyperdet($(Expr(:$, :hd)))) = 2.6305912087811276e7 + 3.23150786296085e7im
T = reshape(0:0.1:1.5, ntuple((_->begin
                        #= /home/hxd/Dropbox/Julia_Projects/GrothendieckUniverse/HyperDet_DP/src/anchored_hyperdet_generated.jl:712 =#
                        n
                    end), m)) |> collect = [0.0 0.2; 0.1 0.3;;; 0.4 0.6; 0.5 0.7;;;; 0.8 1.0; 0.9 1.1;;; 1.2 1.4; 1.3 1.5]
res = compute_hyperdet(HyperDet(T)) = 2.7755575615628914e-17
```

The estimated operations (one multiply plus one add/sub into each $A_{\text{next}}$)
```math
\text{\# updates}[n,d] = \sum_{k=0}^{n-1} \binom{n}{k}^{d-1} (n-k)^{d-1}
```
For this test tensor, the number of updates reads $\approx0.539 \times 10^9$. So if each operation for `Float64` takes about 1ns, this implementation already touches the theoretical limit (double for `ComplexF64`).
