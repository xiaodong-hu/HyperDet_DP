module Anchored_HyperDeterminant

using LinearAlgebra, StaticArrays
using Combinatorics
using MLStyle
using BenchmarkTools

"Type Alias for Subset Mask"
const Mask = UInt

struct HyperDet_DP_Data
    order::Int # tensor size for each dimension
    level::Int
    subset_mask_list::Vector{Mask} # list of all `subset_mask` at this level (size `2^Order`, the number of subsets of `[Order]`)
    subset_mask_idx_list::Vector{Int} # list of index for each `subset_mask` (size `2^Order`)

    subset_mask_complement_set_list::Vector{Vector{Int}} # list of the complement set for each `subset_mask`
    subset_mask_next_insertion_list::Vector{Vector{Int}} # list of next insertion index for each `subset_mask` 
end


"helper method to convert `Int` to `Mask` (UInt)"
@inline _to_mask(x::Int)::Mask = @fastmath one(Mask) << (x - 1) # also handle for x < 0
"helper method to check if element `e` is in the mask"
@inline _has(e::Int, mask::Mask) = @fastmath (mask & _to_mask(e)) != 0



function _build_subset_mask_list(k::Int, n::Int)::Vector{Mask}
    @assert 0 <= k <= n
    mask_list = Vector{Mask}()
    sizehint!(mask_list, binomial(n, k))
    for subset in combinations(1:n, k)
        m = zero(Mask)
        @inbounds for i in subset
            m |= _to_mask(i)
        end
        push!(mask_list, m)
    end
    return mask_list
end



function _build_subset_mask_idx_list(mask_list::Vector{Mask}, n::Int)::Vector{Int}
    mask_idx_list = fill(0, 1 << n)# initialize `2^n` size list
    @inbounds for (i, m) in enumerate(mask_list)
        mask_idx_list[Int(m)+1] = i # for 1-based indexing, we need to add 1
    end
    return mask_idx_list
end


function _build_complement_set_list_for_mask(m::Mask, n::Int)::Vector{Int}
    complement_set = Vector{Int}()
    sizehint!(complement_set, n - count_ones(m))
    for i in 1:n
        if !_has(i, m)
            push!(complement_set, i)
        end
    end
    return complement_set
end


"""
Build the HyperDet DP Data List `Vector{HyperDet_DP_Data}` for ALL DP-level `k = {0,1,...,n}`.
---
The strategy is to build from top level `k = n` down to bottom level `k = 0`, so that when building level `k`, we already have level `k+1` to reference for convenient construction of the next `insertion_idx_list` table.

- Args:
    - `n::Int`: order of the hyperdeterminant (tensor size for each dimension)
"""
function build_hyperdet_dp_data_list(n::Int)::Vector{HyperDet_DP_Data}
    dp_data_list = Vector{HyperDet_DP_Data}(undef, n + 1) # for k = 0...n, plus 1 for 1-based indexing


    # first, build top level `dp_data` when `k = n`, which has empty next insertion lists 
    final_k = n
    final_mask_list = _build_subset_mask_list(final_k, n)
    final_mask_idx_list = _build_subset_mask_idx_list(final_mask_list, n)
    final_complement_set_list = [_build_complement_set_list_for_mask(m, n) for m in final_mask_list]
    final_insertion_idx_list = [Int[] for _ in final_mask_list] # empty insertion lists

    dp_data_list[n+1] = HyperDet_DP_Data(
        n,
        final_k,
        final_mask_list,
        final_mask_idx_list,
        final_complement_set_list,
        final_insertion_idx_list
    )

    # second, build all other levels `k = {n-1,n-2,...,0}` in reverse order
    @inbounds for k in (n-1):-1:0
        mask_list = _build_subset_mask_list(k, n)
        mask_idx_list = _build_subset_mask_idx_list(mask_list, n)
        complement_set_list = [_build_complement_set_list_for_mask(m, n) for m in mask_list]
        insertion_idx_list = Vector{Vector{Int}}(undef, length(mask_list))

        dp_data_next = dp_data_list[k+2]  # previous level k+1
        for (i, m) in enumerate(mask_list)
            complement_set = complement_set_list[i]
            ins_idx = Vector{Int}(undef, length(complement_set))
            for (pos, e) in enumerate(complement_set)
                m_next = @fastmath m | _to_mask(e)
                idx_next = dp_data_next.subset_mask_idx_list[Int(m_next)+1]
                ins_idx[pos] = idx_next
            end
            insertion_idx_list[i] = ins_idx
        end

        dp_data_list[k+1] = HyperDet_DP_Data(
            n,
            k,
            mask_list,
            mask_idx_list,
            complement_set_list,
            insertion_idx_list
        )
    end

    dp_data_list
end


"""
Struct `HyperDet{T,N}` for Anchored Hyperdeterminant
---
Here `T` is the element type, and `N` is the number of dimensions.
- Fields:
    - `order::Int`: tensor size for each dimension
    - `anchored_dim::Int`: default to be the first dimension
    - `fusion_tensor::AbstractArray{T,N}`: fusion tensor 
    - `dp_data_list::Vector{HyperDet_DP_Data}`: precomputed DP data list (useful for both forward and backward passes)
"""
struct HyperDet{T,N}
    order::Int # tensor size for each dimension
    anchored_dim::Int # default to be the first dimension

    fusion_tensor::AbstractArray{T,N}
    dp_data_list::Vector{HyperDet_DP_Data}
end


function HyperDet(fusion_tensor::AbstractArray{T,N}; anchored_dim::Int=1) where {T,N}
    order = size(fusion_tensor, 1)
    @assert all(size(fusion_tensor) .== order) "Check Input! `fusion_tensor` must be cubic!"
    dp_data_list = build_hyperdet_dp_data_list(order)

    return HyperDet{T,N}(order, anchored_dim, fusion_tensor, dp_data_list)
end


"Helper method to set the anchored dimension `anchored_dim=1` by permuting the fusion tensor (as a zero-copy view). We need this prepocessing for unified implementation of the DP algorithm."
function anchor_first_dimension!(fusion_tensor::AbstractArray{T,N}; anchored_dim::Int=1)::AbstractArray{T,N} where {T,N}
    if anchored_dim == 1
        return fusion_tensor
    else
        @assert 1 <= anchored_dim <= N "Check Input! `anchored_dim` must be within `1:N`."
        rest_dims = [d for d in 1:N if d != anchored_dim]
        perm = (anchored_dim, rest_dims...)

        return PermutedDimsArray(fusion_tensor, perm) # zero-copy view
    end
end


"get bitwise parity of position `pos` (for 1-based indexing)"
@inline pos_parity(pos::Int) = (pos - 1) & 1





function run_test()
    m = 4
    n = 9
    T = randn(ComplexF64, ntuple(_ -> n, m)) # test tensor
    @show hd = HyperDet(T; anchored_dim=1)


end


end # module `Anchored_HyperDeterminant`