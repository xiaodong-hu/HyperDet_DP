# HyperDet_DP
DP Algorithm for Combinatorial Hyperdeterminant

## Benchmark
Test for random complex tensor of dimension $d=4$ and order $n=9$ on my laptop (single thread on Intel i7-1365U)
```julia
julia> using HyperDet_DP, BenchmarkTools
julia> begin
    m = 4
    n = 9
    T = randn(ComplexF64, ntuple(_ -> n, m)) # random test tensor
    ft = Fusion_Tensor(T)

    @btime res = compute_hyperdet_and_gradient($ft;) # output hyperdet value, as well as the huge anchored-dim flattened fusion tensor gradient vector
end
#  1.701 s (3351 allocations: 161.66 MiB)
# (-6.365653229000594e7 + 2.741628131887879e8im, ComplexF64[567922.8646662504 - 1.3783433254296961e6im, -5.2145071315917e6 - 8.658125665352223e6im, -9.27656684077422e6 - 4.1219156700152936e6im, 1.0653072329584587e7 - 5.249207986258666e6im, -7.021842223690342e6 + 592388.2516855883im, 1.6307870403111735e6 + 3.247093735116507e6im, 4.208798200174358e6 - 3.1611667092386247e6im, 347721.2721625958 + 3.894339441258952e6im, 2.6320546786466353e6 + 2.905294005358503e6im, -1.0095852370426653e7 + 3.450301947703054e6im  …  -5.565875661856173e6 - 5.186739832448539e6im, -8.43447073441412e6 + 1.058354895459079e7im, -1.1554949546169038e6 - 8.992793189057393e6im, -1.0808528756296209e6 - 2.11753830074713e6im, 8.907805555209354e6 + 6.869225931394937e6im, -35667.9189403131 + 219928.36745744705im, -5.303402324580634e6 - 1.0041280135167545e6im, -4.61450588663335e6 + 4.159491916298389e6im, 6.266467084328787e6 - 3.9890361903469763e6im, -9.353532265213339e6 + 383857.82795866707im])
```

The estimated operations (one multiply plus one add/sub into each $A_{\text{next}}$)
```math
\text{\# updates}[n,d] = \sum_{k=0}^{n-1} \binom{n}{k}^{d-1} (n-k)^{d-1}
```
For this test tensor, the number of updates reads $\approx0.539 \times 10^9$. So if each operation for `Float64` takes about 1ns, this implementation already touches the theoretical limit (double for `ComplexF64`).
