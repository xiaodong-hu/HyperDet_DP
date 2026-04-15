# HyperDet_DP
Construct the **computational graph** for the DP Algorithm of Combinatorial Hyperdeterminant 

--- Similar to neural network, **it enable us to calculate the gradient of the hyperdeterminanat in one single round of evaluation of the hyperdeterminant itself!**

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
#   1.621712 seconds (15.96 k allocations: 161.956 MiB, 0.37% gc time)
# (8.37479764508235e-10 - 2.699240937604834e-9im, ComplexF64[-5.3700492537154805e-9 - 4.488709861706891e-9im, 3.600747525848187e-10 - 9.87304851195127e-10im, 2.2654020703329985e-9 + 3.7367416545648725e-9im, 8.311218166064158e-10 - 1.2746733872219798e-9im, 3.341146591013837e-9 + 2.023750290601119e-9im, -7.634326625396917e-10 - 3.319318829539347e-9im, 2.5357619832252397e-9 - 1.0795351477681868e-9im, -2.0225085848141165e-9 - 1.557182362018377e-9im, -3.175694254977057e-9 + 3.6528016339560505e-9im, 2.7147783879288254e-9 - 1.6219654508013704e-9im  …  3.3485097804973857e-9 + 1.5589358121904971e-10im, 1.7500356256405978e-9 + 3.9351442158592334e-9im, -1.7386968491007844e-9 + 5.850073528382757e-9im, 2.003690127011332e-9 + 3.5394606913918063e-9im, 1.709933178371347e-9 - 4.0982346996203515e-9im, 3.0626049417980684e-9 + 4.27326682908598e-9im, -2.259370090910795e-9 + 1.6436143483115914e-9im, -2.22994255623278e-10 + 2.416071062674621e-9im, 1.072634674049798e-9 + 3.816869531246368e-9im, 3.5173914665427553e-9 - 5.682932813549219e-9im])
```

The estimated operations (one multiply plus one add/sub into each $A_{\text{next}}$)
```math
\text{\# updates}[n,d] = \sum_{k=0}^{n-1} \binom{n}{k}^{d-1} (n-k)^{d-1}
```
For this test tensor, the number of updates reads $\approx0.539 \times 10^9$. So if each operation for `Float64` takes about 1ns, this implementation already touches the theoretical limit (double for `ComplexF64`).
