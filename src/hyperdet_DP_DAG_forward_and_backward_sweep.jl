module Anchored_HyperDeterminant

using LinearAlgebra, StaticArrays
using SparseArrays
using Combinatorics
using MLStyle
using BenchmarkTools


export HyperDet_DP_Data, HyperDet
export compute_hyperdet_and_gradient, compute_hyperdet_and_gradient_with_DAG_data!, compute_hyperdet_under_forward_sweep_of_DAG!, compute_hyperdet_gradient_under_backward_sweep_of_DAG!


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
Struct `HyperDet{T,M}` for Anchored Hyperdeterminant
---
Here `T` is the element type, and `M` is ndim of the fusion tensor: **one for physical particle and the rest `(M-1)` for parton species**.
- Fields:
    - `order::Int`: tensor size for each dimension
    - `anchored_dim::Int`: default to be the first dimension
    - `fusion_tensor::AbstractArray{T,M}`: fusion tensor 
    - `dp_data_list::Vector{HyperDet_DP_Data}`: precomputed DP data list (useful for both forward and backward passes)
"""
struct HyperDet{T,M}
    order::Int # tensor size for each dimension
    anchored_dim::Int # default to be the first dimension

    fusion_tensor::AbstractArray{T,M}
    dp_data_list::Vector{HyperDet_DP_Data}
end

"Constructor for `HyperDet{T,M}` from a _Cubic_ `fusion_tensor` with specified `anchored_dim`"
function HyperDet(fusion_tensor::AbstractArray{T,M}; anchored_dim::Int=1) where {T,M}
    order = size(fusion_tensor, 1)
    @assert all(size(fusion_tensor) .== order) "Check Input! `fusion_tensor` must be cubic!"
    dp_data_list = build_hyperdet_dp_data_list(order)

    return HyperDet{T,M}(order, anchored_dim, fusion_tensor, dp_data_list)
end


"Helper method to set the anchored dimension `anchored_dim=1` by permuting the fusion tensor (as a _zero-copy view_). We need this prepocessing for unified implementation of the DP algorithm."
function anchored_first_dimension!(fusion_tensor::AbstractArray{T,M}; anchored_dim::Int=1) where {T,M}
    if anchored_dim == 1
        return fusion_tensor
    else
        @assert 1 <= anchored_dim <= M "Check Input! `anchored_dim` must be within `1:M`."
        rest_dims = [d for d in 1:M if d != anchored_dim]
        perm = (anchored_dim, rest_dims...)

        return PermutedDimsArray(fusion_tensor, perm) # zero-copy view of the permuted tensor
    end
end


"get bitwise parity of position `pos` (for 1-based indexing)"
@inline pos_parity(pos::Int) = (pos - 1) & 1


"fast allocation of zeroed array via `calloc` (from C library); slightly faster than julia's `zeros`"
function zeros_via_calloc(::Type{T}, dims::Integer...)::Array{T} where T
    ptr = Ptr{T}(Base.Libc.calloc(prod(dims), sizeof(T)))
    return unsafe_wrap(Array{T}, ptr, dims; own=true)
end




"""
DP Alogirithm to Compute Hyperdeterminant `HyperDet{T,M}`
---
of `ndims=M` with anchored dimension `anchored_dim=1` by default. 

The algorithm anchors one dimension (specified by `anchored_dim`), and computes the hyperdeterminant via dynamic programming on the remaining `M-1` dimensions (the parton species). The DP state is a tuple of k-subsets for each free dimension `α = {2,...,M}` as 
```
state_k := ([k]_2, [k]_3,..., [k]_M).
```
The DP table is formally defined as
```
dp_k[[k]_2,...,[k]_M] := ∑_{π_2,...,π_M ∈ S_k}(∏_{α=2}^M sgn(π_α)) ∏_{i=1} T[i, π_2(i),...,π_M(i)],
```
Compare with the standard definition of hyperdeterminant, here we only sum over the permutations of each k-subset. The initial condition is simply `dp_0[∅,...,∅]` The final hyperdeterminant then can be obtained from the DP table at end level `k = n` with full subsets `dp_n[[n]_2,...,[n]_M] ≡ HyperDet(T)`.

Importantly, under this construction, the DP recurrence relation, by adding one new element `j_α ∈ [n]/[k]_α` from the complement set to each k-subset `[k]_α` to form _one term of_ the next-level dp table, is given by
```
dp_{k+1}[[k]_2 ∪ {j_2},...,[k]_m ∪ {j_m}] += (∏_{α=2}^M (-1)^(r_α-1)) * T[k+1,j_2,...,j_m] * dp_k[[k]_2,...,[k]_m],
```
and the total DP-table entry `dp_{k+1}[[k+1]_2,...,[k+1]_M]` is obtained by summing over all possible insertions of `j_α` from the complement sets of `[k]_α`. Here, `r_α` is the position of `j_α`, and `(-1)^(r_α-1)` is the parity sign for the insertion (for the 1-based indexing).
"""
function compute_hyperdet_old(hd::HyperDet{T,M}; forward_evaluation_only::Bool=true) where {T,M}
    n = hd.order
    fusion_tensor::Array{T,M} = anchored_first_dimension!(hd.fusion_tensor; anchored_dim=hd.anchored_dim) |> copy # anchored fusion tensor and create a new copy
    n_partons = M - 1

    max_len = maximum(length(dp_data.subset_mask_list) for dp_data in hd.dp_data_list) # max size of subset mask list among all levels


    # ping-pong buffers for DP tables (for forward sweeping `k={0,1,...,n}`)
    dp_table = zeros_via_calloc(T, max_len^n_partons) # preallocated flattened DP table at current level-k
    dp_table_next = zeros_via_calloc(T, max_len^n_partons) # preallocated flattened DP table at next level-(k+1)
    @inbounds dp_table[1] = one(T) # initial condition dp_0[∅,...,∅] = 1

    dp_table_list = Vector{Vector{T}}(undef, n + 1) # list of ALL DP tables. Each `dp_table_list[k+1]` is the flattened DP table at level-k
    dp_table_list[1] = dp_table # set the first DP table at level-0

    # buffers for DP transitions
    T_slice::Vector{T} = zeros_via_calloc(T, n^n_partons) # preallocated flattened DP transition `T[k+1, j_2, ..., j_M]` for fast indexing
    T_slice_list = Vector{Vector{T}}(undef, n) # list of ALL DP transitions. For (n+1) layers of nodes, there are n layers of transitions. Each `T_slice_list[k]` is the flattened T_slice at level-k 


    # ping-pong buffers for adjoint DP tables (for backward sweeping `k={n,...,0}`)
    adj_dp_table::Vector{T} = zeros_via_calloc(T, max_len^n_partons) # preallocated flattened adjoint DP table at current level-k
    adj_dp_table_next::Vector{T} = zeros_via_calloc(T, max_len^n_partons) # preallocated flattened adjoint DP table at next level-(k+1)
    @inbounds adj_dp_table_next[1] = one(T) # initial condition `∂H/∂dp_n[[n]_2,...,[n]_M] = 1`

    adj_dp_table_list = Vector{Vector{T}}(undef, n + 1) # list of ALL adjoint DP tables. Each `adj_dp_table_list[k+1]` is the flattened adjoint DP table at level-k 
    adj_dp_table_list[n+1] = adj_dp_table_next # set the last adjoint DP table at level-n

    # buffers for adjoint DP transitions
    adj_T_slice::Vector{T} = zeros_via_calloc(T, n^n_partons) # preallocated flattened adjoint DP transition `∂H/∂T[k+1, j_2, ..., j_M]` for fast indexing
    adj_T_slice_list = Vector{Vector{T}}(undef, n) # list of ALL adjoint DP transitions. Each `adj_T_slice_list[k]` is the flattened `adj_T_slice` at level-k


    (forward_res::T, backward_res::Vector{Vector{T}}) = MLStyle.@match M begin
        1 => (first(fusion_tensor), adj_T_slice_list) # trivial case for 1D tensor
        2 => (det(fusion_tensor), adj_T_slice_list)  # matrix determinant for 2D tensor
        3 => begin
            # Forward Sweeping: compute node values
            @inbounds for k in 1:n
                dp_data = hd.dp_data_list[k] # current DP data at level-k
                subset_mask_list = dp_data.subset_mask_list
                complement_set_lists = dp_data.subset_mask_complement_set_list
                insertion_idx_lists = dp_data.subset_mask_next_insertion_list

                copyto!(T_slice, @view fusion_tensor[k, (Colon() for α in 1:n_partons)...]) # extract the k-th slice along the anchored dimension, and directly copy to the preallocated flattened vector `T_slice`. This is doable although `fusion_tensor` is a `PermutedDimsArray` while `T_slice` is a vector, as we are copying a contiguous memory block
                T_slice_list[k] = T_slice

                dp_table_next .= zero(T) # preallocated flattened DP table at next level-(k+1)
                dp_table_list[k+1] = dp_table_next # note: dp_table_list[1] is already set to be the initial value at level-0

                for (i3, _) in enumerate(subset_mask_list)
                    complement_set_3 = complement_set_lists[i3]
                    insertion_idx_list_3 = insertion_idx_lists[i3]
                    for (pos_3, j_3) in enumerate(complement_set_3)
                        new_i3 = insertion_idx_list_3[pos_3]
                        parity_3 = pos_parity(pos_3)

                        for (i2, _) in enumerate(subset_mask_list)
                            complement_set_2 = complement_set_lists[i2]
                            insertion_idx_list_2 = insertion_idx_lists[i2]

                            dp_state_idx = @fastmath i2 + (i3 - 1) * max_len# linear index for DP state at level-k 
                            dp_val = dp_table[dp_state_idx]

                            for (pos_2, j_2) in enumerate(complement_set_2)
                                new_i2 = insertion_idx_list_2[pos_2]
                                parity_2 = pos_parity(pos_2)

                                T_slice_idx = @fastmath j_2 + (j_3 - 1) * n # linear index for DP transition
                                dp_state_idx_next = @fastmath new_i2 + (new_i3 - 1) * max_len # linear index for DP state at level-(k+1)

                                dp_val_next = @fastmath T_slice[T_slice_idx] * dp_val
                                parity = parity_2 ⊻ parity_3
                                if iszero(parity)
                                    dp_table_next[dp_state_idx_next] += dp_val_next
                                else
                                    dp_table_next[dp_state_idx_next] -= dp_val_next
                                end
                            end
                        end
                    end
                end
                (dp_table, dp_table_next) = (dp_table_next, dp_table) # swap buffers pointers to avoid memory allocation
            end

            # Backward Sweeping: compute adjoint node values
            @inbounds for k in n:-1:1
                dp_data = hd.dp_data_list[k]
                subset_mask_list = dp_data.subset_mask_list
                complement_set_lists = dp_data.subset_mask_complement_set_list
                insertion_idx_lists = dp_data.subset_mask_next_insertion_list

                T_slice = T_slice_list[k] # already built during forward pass, extract it
                adj_dp_table .= zero(T) # preallocated flattened adjoint DP table ad level-k
                adj_dp_table_list[k] = adj_dp_table # note: `adj_dp_table_list[end]` is already set to be the initial value at level-n

                adj_T_slice .= zero(T) # preallocated flattened adjoint DP transition at level-k
                adj_T_slice_list[k] = adj_T_slice

                for (i3, _) in enumerate(subset_mask_list)
                    complement_set_3 = complement_set_lists[i3]
                    insertion_idx_list_3 = insertion_idx_lists[i3]
                    for (pos_3, j_3) in enumerate(complement_set_3)
                        new_i3 = insertion_idx_list_3[pos_3]
                        parity_3 = pos_parity(pos_3)

                        for (i2, _) in enumerate(subset_mask_list)
                            complement_set_2 = complement_set_lists[i2]
                            insertion_idx_list_2 = insertion_idx_lists[i2]

                            dp_state_idx = @fastmath i2 + (i3 - 1) * max_len # linear index for DP state at level-k 

                            dp_val = dp_table_list[k][dp_state_idx] # node value at level-k (already built during forward pass)
                            adj_dp_val_acc = adj_dp_table[dp_state_idx] # adjoint node value at level-k (to be accumulated). We want to write into the `adj_dp_table` once to eliminate the readout overhead

                            for (pos_2, j_2) in enumerate(complement_set_2)
                                new_i2 = insertion_idx_list_2[pos_2]
                                parity_2 = pos_parity(pos_2)

                                T_slice_idx = @fastmath j_2 + (j_3 - 1) * n # linear index for DP transition
                                dp_state_idx_next = @fastmath new_i2 + (new_i3 - 1) * max_len # linear index for DP state at level-(k+1)
                                adj_dp_val_next = adj_dp_table_next[dp_state_idx_next]

                                parity = parity_2 ⊻ parity_3

                                adj_T_slice_value = @fastmath dp_val * adj_dp_val_next
                                adj_dp_val = @fastmath T_slice[T_slice_idx] * adj_dp_val_next
                                if iszero(parity)
                                    adj_dp_val_acc += adj_dp_val
                                    adj_T_slice[T_slice_idx] += adj_T_slice_value
                                else
                                    adj_dp_val_acc -= adj_dp_val
                                    adj_T_slice[T_slice_idx] -= adj_T_slice_value
                                end
                            end

                            adj_dp_table[dp_state_idx] = adj_dp_val_acc # write back the accumulated adjoint node value
                        end
                    end
                end
                (adj_dp_table_next, adj_dp_table) = (adj_dp_table, adj_dp_table_next) # swap buffers pointers to avoid memory allocation
            end

            (first(dp_table_list[end]), adj_T_slice_list) # extract final hyperdeterminant result, with gradient
        end
        # 4 => begin
        #     # -------------------------------------
        #     # Forward Sweeping: compute node values
        #     # -------------------------------------
        #     @inbounds for k in 1:n
        #         dp_data = hd.dp_data_list[k] # current DP data at level-k
        #         subset_mask_list = dp_data.subset_mask_list
        #         complement_set_lists = dp_data.subset_mask_complement_set_list
        #         insertion_idx_lists = dp_data.subset_mask_next_insertion_list

        #         copyto!(T_slice, @view fusion_tensor[k, (Colon() for α in 1:n_partons)...]) # extract the k-th slice along the anchored dimension, and directly copy to the preallocated flattened vector `T_slice`. This is doable although `fusion_tensor` is a `PermutedDimsArray` while `T_slice` is a vector, as we are copying a contiguous memory block
        #         T_slice_list[k] = T_slice

        #         dp_table_next .= zero(T) # preallocated flattened DP table at next level-(k+1)
        #         dp_table_list[k+1] = dp_table_next

        #         for (i4, _) in enumerate(subset_mask_list)
        #             complement_set_4 = complement_set_lists[i4]
        #             insertion_idx_list_4 = insertion_idx_lists[i4]
        #             for (pos_4, j_4) in enumerate(complement_set_4)
        #                 new_i4 = insertion_idx_list_4[pos_4]
        #                 parity_4 = pos_parity(pos_4)
        #                 for (i3, _) in enumerate(subset_mask_list)
        #                     complement_set_3 = complement_set_lists[i3]
        #                     insertion_idx_list_3 = insertion_idx_lists[i3]
        #                     for (pos_3, j_3) in enumerate(complement_set_3)
        #                         new_i3 = insertion_idx_list_3[pos_3]
        #                         parity_3 = pos_parity(pos_3)

        #                         for (i2, _) in enumerate(subset_mask_list)
        #                             complement_set_2 = complement_set_lists[i2]
        #                             insertion_idx_list_2 = insertion_idx_lists[i2]

        #                             dp_state_idx = @fastmath i2 + (i3 - 1) * max_len + (i4 - 1) * max_len^2 # linear index for DP state at level-k 
        #                             dp_val = dp_table[dp_state_idx]

        #                             for (pos_2, j_2) in enumerate(complement_set_2)
        #                                 new_i2 = insertion_idx_list_2[pos_2]
        #                                 parity_2 = pos_parity(pos_2)

        #                                 T_slice_idx = @fastmath j_2 + (j_3 - 1) * n + (j_4 - 1) * n^2 # linear index for DP transition
        #                                 dp_state_idx_next = @fastmath new_i2 + (new_i3 - 1) * max_len + (new_i4 - 1) * max_len^2 # linear index for DP state at level-(k+1)

        #                                 dp_val_next = @fastmath T_slice[T_slice_idx] * dp_val
        #                                 parity = parity_2 ⊻ parity_3 ⊻ parity_4
        #                                 if iszero(parity)
        #                                     dp_table_next[dp_state_idx_next] += dp_val_next
        #                                 else
        #                                     dp_table_next[dp_state_idx_next] -= dp_val_next
        #                                 end
        #                             end
        #                         end
        #                     end
        #                 end
        #             end
        #         end
        #         (dp_table, dp_table_next) = (dp_table_next, dp_table) # swap buffers pointers to avoid memory allocation
        #     end


        #     # ----------------------------------------------
        #     # Backward Sweeping: compute adjoint node values
        #     # ----------------------------------------------
        #     @inbounds for k in n:-1:1
        #         dp_data = hd.dp_data_list[k]
        #         subset_mask_list = dp_data.subset_mask_list
        #         complement_set_lists = dp_data.subset_mask_complement_set_list
        #         insertion_idx_lists = dp_data.subset_mask_next_insertion_list

        #         T_slice = T_slice_list[k] # already built during forward pass
        #         adj_dp_table .= zero(T) # preallocated flattened adjoint DP table at current level-k
        #         adj_dp_table_list[k-1] = adj_dp_table

        #         adj_T_slice .= zero(T) # preallocated flattened adjoint DP transition at level-k
        #         adj_T_slice_list[k] = adj_T_slice

        #         for (i4, _) in enumerate(subset_mask_list)
        #             complement_set_4 = complement_set_lists[i4]
        #             insertion_idx_list_4 = insertion_idx_lists[i4]
        #             for (pos_4, j_4) in enumerate(complement_set_4)
        #                 new_i4 = insertion_idx_list_4[pos_4]
        #                 parity_4 = pos_parity(pos_4)
        #                 for (i3, _) in enumerate(subset_mask_list)
        #                     complement_set_3 = complement_set_lists[i3]
        #                     insertion_idx_list_3 = insertion_idx_lists[i3]
        #                     for (pos_3, j_3) in enumerate(complement_set_3)
        #                         new_i3 = insertion_idx_list_3[pos_3]
        #                         parity_3 = pos_parity(pos_3)

        #                         for (i2, _) in enumerate(subset_mask_list)
        #                             complement_set_2 = complement_set_lists[i2]
        #                             insertion_idx_list_2 = insertion_idx_lists[i2]

        #                             dp_state_idx = @fastmath i2 + (i3 - 1) * max_len + (i4 - 1) * max_len^2 # linear index for DP state at level-k 
        #                             dp_val = dp_table_list[k][dp_state_idx] # node value at level-k (already built during forward pass)


        #                             adj_dp_val_acc = adj_dp_table[dp_state_idx] # adjoint node value at level-k (to be accumulated). We want to write into the `adj_dp_table` once to eliminate the readout overhead

        #                             for (pos_2, j_2) in enumerate(complement_set_2)
        #                                 new_i2 = insertion_idx_list_2[pos_2]
        #                                 parity_2 = pos_parity(pos_2)

        #                                 T_slice_idx = @fastmath j_2 + (j_3 - 1) * n + (j_4 - 1) * n^2 # linear index for DP transition
        #                                 dp_state_idx_next = @fastmath new_i2 + (new_i3 - 1) * max_len + (new_i4 - 1) * max_len^2 # linear index for DP state at level-(k+1)
        #                                 adj_dp_val_next = adj_dp_table_next[dp_state_idx_next]

        #                                 parity = parity_2 ⊻ parity_3 ⊻ parity_4

        #                                 adj_T_slice_value = @fastmath dp_val * adj_dp_val_next
        #                                 adj_dp_val = @fastmath T_slice[T_slice_idx] * dp_val
        #                                 if iszero(parity)
        #                                     adj_dp_val_acc += adj_dp_val
        #                                     adj_T_slice[T_slice_idx] += adj_T_slice_value
        #                                 else
        #                                     adj_dp_val_acc -= adj_dp_val
        #                                     adj_T_slice[T_slice_idx] -= adj_T_slice_value
        #                                 end
        #                             end

        #                             adj_dp_table[dp_state_idx] = adj_dp_val_acc # write back the accumulated adjoint node value
        #                         end
        #                     end
        #                 end
        #             end
        #         end
        #         (adj_dp_table_next, adj_dp_table) = (adj_dp_table, adj_dp_table_next) # swap buffers pointers to avoid memory allocation
        #     end

        #     (first(dp_table_list[end]), adj_dp_T_list) # extract final hyperdeterminant result, with gradient
        # end
        _ => error("unimplemented yet!")
    end

    return (forward_res, backward_res)
end



function compute_hyperdet_pinned(hd::HyperDet{T,M}; forward_evaluation_only::Bool=true) where {T,M}
    fusion_tensor = anchored_first_dimension!(hd.fusion_tensor; anchored_dim=hd.anchored_dim) # anchor the dimension for the fusion tensor and allocate a copy

    n_filled = hd.order # filled number of physical particles (equal to the number of partons of each species)
    parton_species = M - 1 # number of parton species (free dimensions), excluding the anchored dimension recognized to be the physical index by default

    max_len = maximum(length(dp_data.subset_mask_list) for dp_data in hd.dp_data_list) # max size of subset mask list among all levels

    # DP table buffers
    dp_table_list = Vector{Vector{T}}(undef, n_filled + 1) # list of ALL DP tables. Each `dp_table_list[k+1]` is the flattened DP table at level-k
    dp_table = zeros(T, max_len^parton_species)
    @inbounds dp_table[1] = one(T) # initial condition dp_0[∅,...,∅] = 1
    dp_table_next = similar(dp_table) # preallocated flattened DP table at next level-(k+1)
    dp_table_list[1] = dp_table # set the first DP table at level-0



    # adjoint DP table buffers
    adj_dp_table_list = Vector{Vector{T}}(undef, n_filled + 1)
    adj_dp_table_next = zeros(T, max_len^parton_species)
    @inbounds adj_dp_table_next[1] = one(T) # boundary condition `∂H/∂dp_n[[n]_2,...,[n]_M] = 1`
    adj_dp_table = similar(adj_dp_table_next)
    adj_dp_table_list[end] = adj_dp_table_next # set the last adjoint DP table at level-n

    T_slice_list = Vector{Vector{T}}(undef, n_filled)
    T_slice = zeros(T, n_filled^parton_species)
    adj_T_slice_list = Vector{Vector{T}}(undef, n_filled)
    adj_T_slice = zeros(T, n_filled^parton_species)


    # adj_fusion_tensor = zeros(T, size(fusion_tensor))

    # Forward Sweeping: compute node values
    forward_res = zero(T)
    forward_res::T = MLStyle.@match M begin
        1 => first(fusion_tensor) # trivial case when fusion tensor only have one single physical dimension
        2 => det(fusion_tensor)  # matrix determinant for 2D tensor
        3 => begin
            @inbounds for k in 1:n_filled
                dp_data = hd.dp_data_list[k] # current DP data at level-k
                subset_mask_list = dp_data.subset_mask_list
                complement_set_lists = dp_data.subset_mask_complement_set_list
                insertion_idx_lists = dp_data.subset_mask_next_insertion_list

                dp_table_list[k+1] = dp_table_next # attach the next DP table to the list. Note: `dp_table_list[1]` is already set to be the initial value at level-0
                dp_table_next .= zero(T) # clear such next DP table (to be filled)

                copyto!(T_slice, fusion_tensor[k, (Colon() for _ in 1:parton_species)...]) # extract the k-th slice along the anchored dimension, and directly copy to the preallocated flattened vector `T_slice`. This is doable although `fusion_tensor` is an array while `T_slice` is a vector, as we are copying a contiguous memory block
                T_slice_list[k] = T_slice # attach current `T_slice` to the list. in our convention `T_slice_list[k]` corresponds to the fusion tensor slice `T[k+1,j_2,...,j_M]`

                for (i3, _) in enumerate(subset_mask_list)
                    complement_set_3 = complement_set_lists[i3]
                    insertion_idx_list_3 = insertion_idx_lists[i3]
                    for (pos_3, j_3) in enumerate(complement_set_3)
                        new_i3 = insertion_idx_list_3[pos_3]
                        parity_3 = pos_parity(pos_3)

                        for (i2, _) in enumerate(subset_mask_list)
                            complement_set_2 = complement_set_lists[i2]
                            insertion_idx_list_2 = insertion_idx_lists[i2]

                            dp_state_idx = @fastmath i2 + (i3 - 1) * max_len # linear index for DP state at level-k 
                            dp_val = dp_table[dp_state_idx]

                            for (pos_2, j_2) in enumerate(complement_set_2)
                                new_i2 = insertion_idx_list_2[pos_2]
                                parity_2 = pos_parity(pos_2)

                                T_slice_idx = @fastmath j_2 + (j_3 - 1) * n_filled # linear index for DP transition
                                dp_val_next = @fastmath T_slice[T_slice_idx] * dp_val # Never use `dp_val_next = @fastmath fusion_tensor[fusion_tensor_idx] * dp_val`. It will somehow allocate huge amount of memory here!

                                dp_state_idx_next = @fastmath new_i2 + (new_i3 - 1) * max_len # linear index for DP state at level-(k+1)
                                parity = parity_2 ⊻ parity_3
                                if iszero(parity)
                                    dp_table_next[dp_state_idx_next] += dp_val_next
                                else
                                    dp_table_next[dp_state_idx_next] -= dp_val_next
                                end
                            end
                        end
                    end
                end
                (dp_table, dp_table_next) = (dp_table_next, dp_table) # swap buffers pointers to update both current and next DP tables
            end
            first(dp_table_list[end]) # extract final hyperdeterminant result
        end

        4 => begin
            @inbounds for k in 1:n_filled
                dp_data = hd.dp_data_list[k] # current DP data at level-k
                subset_mask_list = dp_data.subset_mask_list
                complement_set_lists = dp_data.subset_mask_complement_set_list
                insertion_idx_lists = dp_data.subset_mask_next_insertion_list

                dp_table_list[k+1] = dp_table_next # attach the next DP table to the list. Note: `dp_table_list[1]` is already set to be the initial value at level-0
                dp_table_next .= zero(T) # clear such next DP table to be filled

                copyto!(T_slice, fusion_tensor[k, (Colon() for _ in 1:parton_species)...]) # extract the k-th slice along the anchored dimension, and directly copy to the preallocated flattened vector `T_slice`. This is doable although `fusion_tensor` is an array while `T_slice` is a vector, as we are copying a contiguous memory block
                T_slice_list[k] = T_slice # attach current `T_slice` to the list. in our convention `T_slice_list[k]` corresponds to the fusion tensor slice `T[k+1,j_2,...,j_M]`

                for (i4, _) in enumerate(subset_mask_list)
                    complement_set_4 = complement_set_lists[i4]
                    insertion_idx_list_4 = insertion_idx_lists[i4]
                    for (pos_4, j_4) in enumerate(complement_set_4)
                        new_i4 = insertion_idx_list_4[pos_4]
                        parity_4 = pos_parity(pos_4)
                        for (i3, _) in enumerate(subset_mask_list)
                            complement_set_3 = complement_set_lists[i3]
                            insertion_idx_list_3 = insertion_idx_lists[i3]
                            for (pos_3, j_3) in enumerate(complement_set_3)
                                new_i3 = insertion_idx_list_3[pos_3]
                                parity_3 = pos_parity(pos_3)

                                for (i2, _) in enumerate(subset_mask_list)
                                    complement_set_2 = complement_set_lists[i2]
                                    insertion_idx_list_2 = insertion_idx_lists[i2]

                                    dp_state_idx = @fastmath i2 + (i3 - 1) * max_len + (i4 - 1) * max_len^2 # linear index for DP state at level-k 
                                    dp_val = dp_table[dp_state_idx]

                                    for (pos_2, j_2) in enumerate(complement_set_2)
                                        new_i2 = insertion_idx_list_2[pos_2]
                                        parity_2 = pos_parity(pos_2)

                                        T_slice_idx = @fastmath j_2 + (j_3 - 1) * n_filled + (j_4 - 1) * n_filled^2 # linear index for DP transition
                                        dp_val_next = @fastmath T_slice[T_slice_idx] * dp_val

                                        dp_state_idx_next = @fastmath new_i2 + (new_i3 - 1) * max_len + (new_i4 - 1) * max_len^2 # linear index for DP state at level-(k+1)
                                        parity = parity_2 ⊻ parity_3 ⊻ parity_4
                                        if iszero(parity)
                                            dp_table_next[dp_state_idx_next] += dp_val_next
                                        else
                                            dp_table_next[dp_state_idx_next] -= dp_val_next
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
                (dp_table, dp_table_next) = (dp_table_next, dp_table) # swap buffers pointers to update both current and next DP tables
            end
            first(dp_table_list[end]) # extract final hyperdeterminant result
        end

        _ => zero(T) # placeholder for generic M≥3 case
    end

    # Backward Sweeping: compute adjoint node values
    backward_res::Vector{Vector{T}} = adj_T_slice_list
    if !forward_evaluation_only
        backward_res = MLStyle.@match M begin
            1 => [[one(T)] for _ in 1:n_filled] # trivial case when fusion tensor only have one single physical dimension
            2 => error("unimplemented yet!")  # matrix determinant for 2D tensor
            3 => begin
                @inbounds for k in n_filled:-1:1
                    dp_data = hd.dp_data_list[k]
                    subset_mask_list = dp_data.subset_mask_list
                    complement_set_lists = dp_data.subset_mask_complement_set_list
                    insertion_idx_lists = dp_data.subset_mask_next_insertion_list

                    dp_table = dp_table_list[k] # dp table at level k (already built during forward pass)
                    T_slice = T_slice_list[k] # in our convention `T_slice_list[k]` corresponds to the fusion tensor slice `T[k+1,j_2,...,j_M]` (already built during forward pass)

                    adj_dp_table_list[k] = adj_dp_table # attach the next adjoint DP table to the list. Note: `adj_dp_table_list[end]` is already set to be the initial value at level-n
                    adj_dp_table .= zero(T) # clear such next adjoint DP table (to be filled)

                    adj_T_slice_list[k] = adj_T_slice # attach current `adj_T_slice` to the list
                    adj_T_slice .= zero(T) # clear adjoint DP transition at level-k (to be filled)

                    for (i3, _) in enumerate(subset_mask_list)
                        complement_set_3 = complement_set_lists[i3]
                        insertion_idx_list_3 = insertion_idx_lists[i3]
                        for (pos_3, j_3) in enumerate(complement_set_3)
                            new_i3 = insertion_idx_list_3[pos_3]
                            parity_3 = pos_parity(pos_3)

                            for (i2, _) in enumerate(subset_mask_list)
                                complement_set_2 = complement_set_lists[i2]
                                insertion_idx_list_2 = insertion_idx_lists[i2]

                                dp_state_idx = @fastmath i2 + (i3 - 1) * max_len # linear index for DP state at level-k 

                                dp_val = dp_table[dp_state_idx] # node value at level-k 
                                adj_dp_val_acc = adj_dp_table[dp_state_idx] # adjoint node value at level-k (to be accumulated). We want to write into the `adj_dp_table` once to eliminate the readout overhead

                                for (pos_2, j_2) in enumerate(complement_set_2)
                                    new_i2 = insertion_idx_list_2[pos_2]
                                    parity_2 = pos_parity(pos_2)

                                    dp_state_idx_next = @fastmath new_i2 + (new_i3 - 1) * max_len # linear index for DP state at level-(k+1)
                                    adj_dp_val_next = adj_dp_table_next[dp_state_idx_next]

                                    T_slice_idx = @fastmath j_2 + (j_3 - 1) * n_filled # linear index for DP transition
                                    adj_T_slice_value = @fastmath dp_val * adj_dp_val_next
                                    adj_dp_val = @fastmath T_slice[T_slice_idx] * adj_dp_val_next
                                    # adj_dp_val = @fastmath fusion_tensor[k, j_2, j_3] * adj_dp_val_next

                                    parity = parity_2 ⊻ parity_3
                                    if iszero(parity)
                                        adj_dp_val_acc += adj_dp_val
                                        adj_T_slice[T_slice_idx] += adj_T_slice_value
                                        # adj_fusion_tensor[k, j_2, j_3] += adj_T_slice_value
                                    else
                                        adj_dp_val_acc -= adj_dp_val
                                        adj_T_slice[T_slice_idx] -= adj_T_slice_value
                                        # adj_fusion_tensor[k, j_2, j_3] -= adj_T_slice_value
                                    end
                                end

                                adj_dp_table[dp_state_idx] = adj_dp_val_acc # write back the accumulated adjoint node value
                            end
                        end
                    end
                    (adj_dp_table_next, adj_dp_table) = (adj_dp_table, adj_dp_table_next) # swap buffers pointers to avoid memory allocation
                end

                adj_T_slice_list # extract gradient slices
            end
            _ => error("unimplemented yet!")
        end
    end

    return (forward_res, backward_res)
end




"Generated forward sweep for generic M ≥ 3 (fills dp_table_list and T_slice_list)."
@generated function _compute_hyperdet_under_forward_sweep_of_DAG_generic!(
    hd::HyperDet{T,M};
    dp_table_list::Vector{Vector{T}},
    adj_dp_table_list::Vector{Vector{T}},
    T_slice_list::Vector{Vector{T}},
    adj_T_slice_list::Vector{Vector{T}}
)::T where {T,M}
    M >= 3 || error("M must be ≥ 3")

    n_partons = M - 1

    # ---- symbol helpers ----
    i_sym(d) = Symbol("i$(d)")
    pos_sym(d) = Symbol("pos_$(d)")
    j_sym(d) = Symbol("j_$(d)")
    new_i_sym(d) = Symbol("new_i$(d)")
    parity_sym(d) = Symbol("parity_$(d)")

    complement_set_sym(d) = Symbol("complement_set_$(d)")
    insertion_idx_list_sym(d) = Symbol("insertion_idx_list_$(d)")

    # dp_state_idx = i2 + (i3-1)*max_len + (i4-1)*max_len^2 + ...
    dp_state_idx_expr = :(i2)
    for d in 3:M
        dp_state_idx_expr = :($dp_state_idx_expr + ($(i_sym(d)) - 1) * max_len^($(d - 2)))
    end

    # dp_state_idx_next = new_i2 + (new_i3-1)*max_len + (new_i4-1)*max_len^2 + ...
    dp_state_idx_next_expr = :(new_i2)
    for d in 3:M
        dp_state_idx_next_expr = :($dp_state_idx_next_expr + ($(new_i_sym(d)) - 1) * max_len^($(d - 2)))
    end

    # T_slice_idx = j_2 + (j_3-1)*n_filled + (j_4-1)*n_filled^2 + ...
    T_slice_idx_expr = :(j_2)
    for d in 3:M
        T_slice_idx_expr = :($T_slice_idx_expr + ($(j_sym(d)) - 1) * n_filled^($(d - 2)))
    end

    # parity = parity_2 ⊻ parity_3 ⊻ ... ⊻ parity_M
    parity_expr = :(parity_2)
    for d in 3:M
        parity_expr = :($parity_expr ⊻ $(parity_sym(d)))
    end

    # view expression: fusion_tensor[k, :, :, ..., :]
    slice_view = Expr(:call, :view, :fusion_tensor, :k, (:(Colon()) for _ in 1:n_partons)...)

    # -------------------------
    # innermost i2 block (matches your M=3,4 hand-writing)
    # -------------------------
    inner_i2_block = quote
        for (i2, _) in enumerate(subset_mask_list)
            complement_set_2 = complement_set_lists[i2]
            insertion_idx_list_2 = insertion_idx_lists[i2]

            dp_state_idx = @fastmath $dp_state_idx_expr
            dp_val = dp_table_list[k][dp_state_idx]

            for (pos_2, j_2) in enumerate(complement_set_2)
                new_i2 = insertion_idx_list_2[pos_2]
                parity_2 = pos_parity(pos_2)

                T_slice_idx = @fastmath $T_slice_idx_expr
                dp_val_next = @fastmath T_slice_list[k][T_slice_idx] * dp_val
                dp_state_idx_next = @fastmath $dp_state_idx_next_expr

                if iszero($parity_expr)
                    dp_table_list[k+1][dp_state_idx_next] += dp_val_next
                else
                    dp_table_list[k+1][dp_state_idx_next] -= dp_val_next
                end
            end
        end
    end

    # -------------------------
    # wrap dimensions d = 3..M as outer loops in the SAME order as your hand-writing:
    # for (iM) for (pos_M,j_M) ... for (i3) for (pos_3,j_3) for (i2) for (pos_2,j_2)
    # -------------------------
    function wrap_dim(d::Int, inner::Expr)
        i_d = i_sym(d)
        pos_d = pos_sym(d)
        j_d = j_sym(d)
        new_i_d = new_i_sym(d)
        parity_d = parity_sym(d)

        comp_d = complement_set_sym(d)
        ins_d = insertion_idx_list_sym(d)

        return quote
            for ($i_d, _) in enumerate(subset_mask_list)
                $comp_d = complement_set_lists[$i_d]
                $ins_d = insertion_idx_lists[$i_d]
                for ($pos_d, $j_d) in enumerate($comp_d)
                    $new_i_d = $ins_d[$pos_d]
                    $parity_d = pos_parity($pos_d)
                    $inner
                end
            end
        end
    end

    loops_block = inner_i2_block
    for d in M:-1:3
        loops_block = wrap_dim(d, loops_block)
    end

    return quote
        fusion_tensor = anchored_first_dimension!(hd.fusion_tensor; anchored_dim=hd.anchored_dim) # anchor the dimension for the fusion tensor and allocate a copy
        n_filled = hd.order # filled number of physical particles (equal to the number of partons of each species)
        parton_species = M - 1 # number of parton species (free dimensions), excluding the anchored dimension recognized to be the physical index by default

        max_len = 0
        @inbounds for dp_data in hd.dp_data_list
            l = length(dp_data.subset_mask_list)
            if l > max_len
                max_len = l
            end
        end # NEVER use `maximum(length(dp_data.subset_mask_list) for dp_data in hd.dp_data_list)` here: it is NOT pure!

        @inbounds for k in 1:n_filled
            dp_data = hd.dp_data_list[k]
            subset_mask_list = dp_data.subset_mask_list
            complement_set_lists = dp_data.subset_mask_complement_set_list
            insertion_idx_lists = dp_data.subset_mask_next_insertion_list

            copyto!(T_slice_list[k], $slice_view)
            # fill!(dp_table_list[k+1], zero(T)) # clear the next DP table to be filled (although it is already zeroed, but just to be safe here)

            $loops_block
        end

        first(dp_table_list[end])
    end
end



"compute hyperdeterminant under forward sweep of DAG"
function compute_hyperdet_under_forward_sweep_of_DAG!(
    hd::HyperDet{T,M};
    dp_table_list::Vector{Vector{T}},
    adj_dp_table_list::Vector{Vector{T}},
    T_slice_list::Vector{Vector{T}},
    adj_T_slice_list::Vector{Vector{T}}
)::T where {T,M}
    # fusion_tensor = anchored_first_dimension!(hd.fusion_tensor; anchored_dim=hd.anchored_dim) # anchor the dimension for the fusion tensor and allocate a copy
    # n_filled = hd.order # filled number of physical particles (equal to the number of partons of each species)
    # parton_species = M - 1 # number of parton species (free dimensions), excluding the anchored dimension recognized to be the physical index by default
    # max_len = maximum(length(dp_data.subset_mask_list) for dp_data in hd.dp_data_list) # max size of subset mask list among all levels

    forward_res::T = MLStyle.@match M begin
        1 => first(hd.fusion_tensor) # trivial case when fusion tensor only have one single physical dimension
        2 => det(hd.fusion_tensor)  # matrix determinant for 2D tensor
        # 3 => begin
        #     @inbounds for k in 1:n_filled
        #         dp_data = hd.dp_data_list[k] # current DP data at level-k
        #         subset_mask_list = dp_data.subset_mask_list
        #         complement_set_lists = dp_data.subset_mask_complement_set_list
        #         insertion_idx_lists = dp_data.subset_mask_next_insertion_list

        #         copyto!(T_slice_list[k], fusion_tensor[k, (Colon() for _ in 1:parton_species)...]) # extract the k-th slice along the anchored dimension, and directly copy to the preallocated flattened vector `T_slice`. This is doable although `fusion_tensor` is an array while `T_slice` is a vector, as we are copying a contiguous memory block

        #         for (i3, _) in enumerate(subset_mask_list)
        #             complement_set_3 = complement_set_lists[i3]
        #             insertion_idx_list_3 = insertion_idx_lists[i3]
        #             for (pos_3, j_3) in enumerate(complement_set_3)
        #                 new_i3 = insertion_idx_list_3[pos_3]
        #                 parity_3 = pos_parity(pos_3)

        #                 for (i2, _) in enumerate(subset_mask_list)
        #                     complement_set_2 = complement_set_lists[i2]
        #                     insertion_idx_list_2 = insertion_idx_lists[i2]

        #                     dp_state_idx = @fastmath i2 + (i3 - 1) * max_len # linear index for DP state at level-k 
        #                     # dp_val = dp_table[dp_state_idx]
        #                     dp_val = dp_table_list[k][dp_state_idx] # node value at level-k (already built and stored)

        #                     for (pos_2, j_2) in enumerate(complement_set_2)
        #                         new_i2 = insertion_idx_list_2[pos_2]
        #                         parity_2 = pos_parity(pos_2)

        #                         T_slice_idx = @fastmath j_2 + (j_3 - 1) * n_filled # linear index for DP transition
        #                         dp_val_next = @fastmath T_slice_list[k][T_slice_idx] * dp_val # Never use `dp_val_next = @fastmath fusion_tensor[fusion_tensor_idx] * dp_val`. It will somehow allocate huge amount of memory here!

        #                         dp_state_idx_next = @fastmath new_i2 + (new_i3 - 1) * max_len # linear index for DP state at level-(k+1)
        #                         if iszero(parity_2 ⊻ parity_3)
        #                             dp_table_list[k+1][dp_state_idx_next] += dp_val_next
        #                         else
        #                             dp_table_list[k+1][dp_state_idx_next] -= dp_val_next
        #                         end
        #                     end
        #                 end
        #             end
        #         end
        #     end
        #     first(dp_table_list[end]) # extract final hyperdeterminant result
        # end
        # 4 => begin
        #     @inbounds for k in 1:n_filled
        #         dp_data = hd.dp_data_list[k] # current DP data at level-k
        #         subset_mask_list = dp_data.subset_mask_list
        #         complement_set_lists = dp_data.subset_mask_complement_set_list
        #         insertion_idx_lists = dp_data.subset_mask_next_insertion_list

        #         copyto!(T_slice_list[k], fusion_tensor[k, (Colon() for _ in 1:parton_species)...]) # extract the k-th slice along the anchored dimension, and directly copy to the preallocated flattened vector `T_slice`. This is doable although `fusion_tensor` is an array while `T_slice` is a vector, as we are copying a contiguous memory block

        #         for (i4, _) in enumerate(subset_mask_list)
        #             complement_set_4 = complement_set_lists[i4]
        #             insertion_idx_list_4 = insertion_idx_lists[i4]
        #             for (pos_4, j_4) in enumerate(complement_set_4)
        #                 new_i4 = insertion_idx_list_4[pos_4]
        #                 parity_4 = pos_parity(pos_4)

        #                 for (i3, _) in enumerate(subset_mask_list)
        #                     complement_set_3 = complement_set_lists[i3]
        #                     insertion_idx_list_3 = insertion_idx_lists[i3]
        #                     for (pos_3, j_3) in enumerate(complement_set_3)
        #                         new_i3 = insertion_idx_list_3[pos_3]
        #                         parity_3 = pos_parity(pos_3)

        #                         for (i2, _) in enumerate(subset_mask_list)
        #                             complement_set_2 = complement_set_lists[i2]
        #                             insertion_idx_list_2 = insertion_idx_lists[i2]

        #                             dp_state_idx = @fastmath i2 + (i3 - 1) * max_len # linear index for DP state at level-k 
        #                             # dp_val = dp_table[dp_state_idx]
        #                             dp_val = dp_table_list[k][dp_state_idx] # node value at level-k (already built and stored)

        #                             for (pos_2, j_2) in enumerate(complement_set_2)
        #                                 new_i2 = insertion_idx_list_2[pos_2]
        #                                 parity_2 = pos_parity(pos_2)

        #                                 T_slice_idx = @fastmath j_2 + (j_3 - 1) * n_filled + (j_4 - 1) * n_filled^2 # linear index for DP transition
        #                                 dp_val_next = @fastmath T_slice_list[k][T_slice_idx] * dp_val # Never use `dp_val_next = @fastmath fusion_tensor[fusion_tensor_idx] * dp_val`. It will somehow allocate huge amount of memory here!

        #                                 dp_state_idx_next = @fastmath new_i2 + (new_i3 - 1) * max_len + (new_i4 - 1) * max_len^2 # linear index for DP state at level-(k+1)
        #                                 if iszero(parity_2 ⊻ parity_3 ⊻ parity_4)
        #                                     dp_table_list[k+1][dp_state_idx_next] += dp_val_next
        #                                 else
        #                                     dp_table_list[k+1][dp_state_idx_next] -= dp_val_next
        #                                 end
        #                             end
        #                         end
        #                     end
        #                 end
        #             end
        #         end
        #     end
        #     first(dp_table_list[end]) # extract final hyperdeterminant result
        # end
        _ => _compute_hyperdet_under_forward_sweep_of_DAG_generic!(
            hd;
            dp_table_list=dp_table_list,
            adj_dp_table_list=adj_dp_table_list,
            T_slice_list=T_slice_list,
            adj_T_slice_list=adj_T_slice_list
        )
    end

    return forward_res
end




"Generated backward sweep for generic M ≥ 3 (fills adj_dp_table_list and adj_T_slice_list)."
@generated function _compute_hyperdet_gradient_under_backward_sweep_of_DAG_generic!(
    hd::HyperDet{T,M};
    dp_table_list::Vector{Vector{T}},
    adj_dp_table_list::Vector{Vector{T}},
    T_slice_list::Vector{Vector{T}},
    adj_T_slice_list::Vector{Vector{T}}
)::Vector{Vector{T}} where {T,M}
    M >= 2 || error("M must be ≥ 2")

    i_sym(d) = Symbol("i$(d)")
    pos_sym(d) = Symbol("pos_$(d)")
    j_sym(d) = Symbol("j_$(d)")
    new_i_sym(d) = Symbol("new_i$(d)")
    parity_sym(d) = Symbol("parity_$(d)")

    complement_set_sym(d) = Symbol("complement_set_$(d)")
    insertion_idx_list_sym(d) = Symbol("insertion_idx_list_$(d)")

    # dp_state_idx = i2 + (i3-1)*max_len + (i4-1)*max_len^2 + ...
    dp_state_idx_expr = :(i2)
    for d in 3:M
        dp_state_idx_expr = :($dp_state_idx_expr + ($(i_sym(d)) - 1) * max_len^($(d - 2)))
    end

    # dp_state_idx_next = new_i2 + (new_i3-1)*max_len + (new_i4-1)*max_len^2 + ...
    dp_state_idx_next_expr = :(new_i2)
    for d in 3:M
        dp_state_idx_next_expr = :($dp_state_idx_next_expr + ($(new_i_sym(d)) - 1) * max_len^($(d - 2)))
    end

    # T_slice_idx = j_2 + (j_3-1)*n_filled + (j_4-1)*n_filled^2 + ...
    T_slice_idx_expr = :(j_2)
    for d in 3:M
        T_slice_idx_expr = :($T_slice_idx_expr + ($(j_sym(d)) - 1) * n_filled^($(d - 2)))
    end

    # parity = parity_2 ⊻ parity_3 ⊻ ... ⊻ parity_M
    parity_expr = :(parity_2)
    for d in 3:M
        parity_expr = :($parity_expr ⊻ $(parity_sym(d)))
    end

    # innermost i2 block (mirrors your M=3/M=4 backward logic)
    inner_i2_block = quote
        for (i2, _) in enumerate(subset_mask_list)
            complement_set_2 = complement_set_lists[i2]
            insertion_idx_list_2 = insertion_idx_lists[i2]

            dp_state_idx = @fastmath $dp_state_idx_expr
            dp_val = dp_table[dp_state_idx]

            for (pos_2, j_2) in enumerate(complement_set_2)
                new_i2 = insertion_idx_list_2[pos_2]
                parity_2 = pos_parity(pos_2)

                dp_state_idx_next = @fastmath $dp_state_idx_next_expr
                adj_dp_val_next = adj_dp_table_list[k+1][dp_state_idx_next]

                T_slice_idx = @fastmath $T_slice_idx_expr
                adj_dp_val = @fastmath T_slice[T_slice_idx] * adj_dp_val_next
                adj_T_slice_value = @fastmath dp_val * adj_dp_val_next

                if iszero($parity_expr)
                    adj_dp_table_list[k][dp_state_idx] += adj_dp_val
                    adj_T_slice_list[k][T_slice_idx] += adj_T_slice_value
                else
                    adj_dp_table_list[k][dp_state_idx] -= adj_dp_val
                    adj_T_slice_list[k][T_slice_idx] -= adj_T_slice_value
                end
            end
        end
    end

    function wrap_dim(d::Int, inner::Expr)
        i_d = i_sym(d)
        pos_d = pos_sym(d)
        j_d = j_sym(d)
        new_i_d = new_i_sym(d)
        parity_d = parity_sym(d)

        comp_d = complement_set_sym(d)
        ins_d = insertion_idx_list_sym(d)

        return quote
            for ($i_d, _) in enumerate(subset_mask_list)
                $comp_d = complement_set_lists[$i_d]
                $ins_d = insertion_idx_lists[$i_d]
                for ($pos_d, $j_d) in enumerate($comp_d)
                    $new_i_d = $ins_d[$pos_d]
                    $parity_d = pos_parity($pos_d)
                    $inner
                end
            end
        end
    end

    loops_block = inner_i2_block
    for d in M:-1:3
        loops_block = wrap_dim(d, loops_block)
    end

    return quote
        fusion_tensor = anchored_first_dimension!(hd.fusion_tensor; anchored_dim=hd.anchored_dim) # anchor the dimension for the fusion tensor and allocate a copy
        n_filled = hd.order # filled number of physical particles (equal to the number of partons of each species)
        parton_species = M - 1 # number of parton species (free dimensions), excluding the anchored dimension recognized to be the physical index by default

        max_len = 0
        @inbounds for dp_data in hd.dp_data_list
            l = length(dp_data.subset_mask_list)
            if l > max_len
                max_len = l
            end
        end # NEVER use `maximum(length(dp_data.subset_mask_list) for dp_data in hd.dp_data_list)` here: it is NOT pure!

        @inbounds for k in n_filled:-1:1
            dp_data = hd.dp_data_list[k]
            subset_mask_list = dp_data.subset_mask_list
            complement_set_lists = dp_data.subset_mask_complement_set_list
            insertion_idx_lists = dp_data.subset_mask_next_insertion_list

            dp_table = dp_table_list[k]
            T_slice = T_slice_list[k]

            # clear adjoint buffers to be filled (although they are already zeroed, but just to be safe here)
            # fill!(adj_dp_table_list[k], zero(T))
            # fill!(adj_T_slice_list[k], zero(T))

            $loops_block
        end

        adj_T_slice_list
    end
end





"compute the gradient of hyperdeterminant under backward sweep of DAG"
function compute_hyperdet_gradient_under_backward_sweep_of_DAG!(
    hd::HyperDet{T,M};
    dp_table_list::Vector{Vector{T}},
    adj_dp_table_list::Vector{Vector{T}},
    T_slice_list::Vector{Vector{T}},
    adj_T_slice_list::Vector{Vector{T}}
)::Vector{Vector{T}} where {T,M}
    # fusion_tensor = anchored_first_dimension!(hd.fusion_tensor; anchored_dim=hd.anchored_dim) # anchor the dimension for the fusion tensor and allocate a copy
    n_filled = hd.order # filled number of physical particles (equal to the number of partons of each species)
    # parton_species = M - 1 # number of parton species (free dimensions), excluding the anchored dimension recognized to be the physical index by default
    # max_len = maximum(length(dp_data.subset_mask_list) for dp_data in hd.dp_data_list) # max size of subset mask list among all levels

    backward_res::Vector{Vector{T}} = MLStyle.@match M begin
        1 => [[one(T)] for _ in 1:n_filled] # trivial case when fusion tensor only have one single physical dimension
        # 2 => begin
        #     @inbounds for k in n_filled:-1:1
        #         dp_data = hd.dp_data_list[k]
        #         subset_mask_list = dp_data.subset_mask_list
        #         complement_set_lists = dp_data.subset_mask_complement_set_list
        #         insertion_idx_lists = dp_data.subset_mask_next_insertion_list

        #         dp_table = dp_table_list[k] # dp table at level k (already built during forward pass)
        #         T_slice = T_slice_list[k] # in our convention `T_slice_list[k]` corresponds to the fusion tensor slice `T[k+1,j_2,...,j_M]` (already built during forward pass)

        #         for (i2, _) in enumerate(subset_mask_list)
        #             complement_set_2 = complement_set_lists[i2]
        #             insertion_idx_list_2 = insertion_idx_lists[i2]

        #             dp_state_idx = i2 # linear index for DP state at level-k 

        #             dp_val = dp_table[dp_state_idx] # node value at level-k 
        #             for (pos_2, j_2) in enumerate(complement_set_2)
        #                 new_i2 = insertion_idx_list_2[pos_2]
        #                 parity_2 = pos_parity(pos_2)

        #                 dp_state_idx_next = new_i2 # linear index for DP state at level-(k+1)
        #                 adj_dp_val_next = adj_dp_table_list[k+1][dp_state_idx_next]

        #                 T_slice_idx = j_2 # linear index for DP transition
        #                 adj_dp_val = @fastmath T_slice[T_slice_idx] * adj_dp_val_next

        #                 adj_T_slice_value = @fastmath dp_val * adj_dp_val_next
        #                 if iszero(parity_2)
        #                     adj_dp_table_list[k][dp_state_idx] += adj_dp_val
        #                     adj_T_slice_list[k][T_slice_idx] += adj_T_slice_value
        #                 else
        #                     adj_dp_table_list[k][dp_state_idx] -= adj_dp_val
        #                     adj_T_slice_list[k][T_slice_idx] -= adj_T_slice_value
        #                 end
        #             end
        #         end
        #     end
        #     adj_T_slice_list # extract gradient slices
        # end
        # 3 => begin
        #     @inbounds for k in n_filled:-1:1
        #         dp_data = hd.dp_data_list[k]
        #         subset_mask_list = dp_data.subset_mask_list
        #         complement_set_lists = dp_data.subset_mask_complement_set_list
        #         insertion_idx_lists = dp_data.subset_mask_next_insertion_list

        #         dp_table = dp_table_list[k] # dp table at level k (already built during forward pass)
        #         T_slice = T_slice_list[k] # in our convention `T_slice_list[k]` corresponds to the fusion tensor slice `T[k+1,j_2,...,j_M]` (already built during forward pass)

        #         for (i3, _) in enumerate(subset_mask_list)
        #             complement_set_3 = complement_set_lists[i3]
        #             insertion_idx_list_3 = insertion_idx_lists[i3]
        #             for (pos_3, j_3) in enumerate(complement_set_3)
        #                 new_i3 = insertion_idx_list_3[pos_3]
        #                 parity_3 = pos_parity(pos_3)

        #                 for (i2, _) in enumerate(subset_mask_list)
        #                     complement_set_2 = complement_set_lists[i2]
        #                     insertion_idx_list_2 = insertion_idx_lists[i2]

        #                     dp_state_idx = @fastmath i2 + (i3 - 1) * max_len # linear index for DP state at level-k 

        #                     dp_val = dp_table[dp_state_idx] # node value at level-k 
        #                     for (pos_2, j_2) in enumerate(complement_set_2)
        #                         new_i2 = insertion_idx_list_2[pos_2]
        #                         parity_2 = pos_parity(pos_2)

        #                         dp_state_idx_next = @fastmath new_i2 + (new_i3 - 1) * max_len # linear index for DP state at level-(k+1)
        #                         adj_dp_val_next = adj_dp_table_list[k+1][dp_state_idx_next]

        #                         T_slice_idx = @fastmath j_2 + (j_3 - 1) * n_filled # linear index for DP transition
        #                         adj_dp_val = @fastmath T_slice[T_slice_idx] * adj_dp_val_next

        #                         adj_T_slice_value = @fastmath dp_val * adj_dp_val_next
        #                         if iszero(parity_2 ⊻ parity_3)
        #                             adj_dp_table_list[k][dp_state_idx] += adj_dp_val
        #                             adj_T_slice_list[k][T_slice_idx] += adj_T_slice_value
        #                         else
        #                             adj_dp_table_list[k][dp_state_idx] -= adj_dp_val
        #                             adj_T_slice_list[k][T_slice_idx] -= adj_T_slice_value
        #                         end
        #                     end
        #                 end
        #             end
        #         end
        #     end
        #     adj_T_slice_list # extract gradient slices
        # end
        # 4 => begin
        #     @inbounds for k in n_filled:-1:1
        #         dp_data = hd.dp_data_list[k]
        #         subset_mask_list = dp_data.subset_mask_list
        #         complement_set_lists = dp_data.subset_mask_complement_set_list
        #         insertion_idx_lists = dp_data.subset_mask_next_insertion_list

        #         dp_table = dp_table_list[k] # dp table at level k (already built during forward pass)
        #         T_slice = T_slice_list[k] # in our convention `T_slice_list[k]` corresponds to the fusion tensor slice `T[k+1,j_2,...,j_M]` (already built during forward pass)

        #         for (i4, _) in enumerate(subset_mask_list)
        #             complement_set_4 = complement_set_lists[i4]
        #             insertion_idx_list_4 = insertion_idx_lists[i4]
        #             for (pos_4, j_4) in enumerate(complement_set_4)
        #                 new_i4 = insertion_idx_list_4[pos_4]
        #                 parity_4 = pos_parity(pos_4)

        #                 for (i3, _) in enumerate(subset_mask_list)
        #                     complement_set_3 = complement_set_lists[i3]
        #                     insertion_idx_list_3 = insertion_idx_lists[i3]
        #                     for (pos_3, j_3) in enumerate(complement_set_3)
        #                         new_i3 = insertion_idx_list_3[pos_3]
        #                         parity_3 = pos_parity(pos_3)

        #                         for (i2, _) in enumerate(subset_mask_list)
        #                             complement_set_2 = complement_set_lists[i2]
        #                             insertion_idx_list_2 = insertion_idx_lists[i2]

        #                             dp_state_idx = @fastmath i2 + (i3 - 1) * max_len + (i4 - 1) * max_len^2 # linear index for DP state at level-k 

        #                             dp_val = dp_table[dp_state_idx] # node value at level-k 
        #                             for (pos_2, j_2) in enumerate(complement_set_2)
        #                                 new_i2 = insertion_idx_list_2[pos_2]
        #                                 parity_2 = pos_parity(pos_2)

        #                                 dp_state_idx_next = @fastmath new_i2 + (new_i3 - 1) * max_len + (new_i4 - 1) * max_len^2 # linear index for DP state at level-(k+1)
        #                                 adj_dp_val_next = adj_dp_table_list[k+1][dp_state_idx_next]

        #                                 T_slice_idx = @fastmath j_2 + (j_3 - 1) * n_filled + (j_4 - 1) * n_filled^2 # linear index for DP transition
        #                                 adj_dp_val = @fastmath T_slice[T_slice_idx] * adj_dp_val_next

        #                                 adj_T_slice_value = @fastmath dp_val * adj_dp_val_next
        #                                 if iszero(parity_2 ⊻ parity_3 ⊻ parity_4)
        #                                     adj_dp_table_list[k][dp_state_idx] += adj_dp_val
        #                                     adj_T_slice_list[k][T_slice_idx] += adj_T_slice_value
        #                                 else
        #                                     adj_dp_table_list[k][dp_state_idx] -= adj_dp_val
        #                                     adj_T_slice_list[k][T_slice_idx] -= adj_T_slice_value
        #                                 end
        #                             end
        #                         end
        #                     end
        #                 end
        #             end
        #         end
        #     end
        #     adj_T_slice_list # extract gradient slices
        # end
        _ => _compute_hyperdet_gradient_under_backward_sweep_of_DAG_generic!(
            hd;
            dp_table_list=dp_table_list,
            adj_dp_table_list=adj_dp_table_list,
            T_slice_list=T_slice_list,
            adj_T_slice_list=adj_T_slice_list
        )
    end

    return backward_res
end

"compute `(hyperdet_value, grad_tensor)` using preallocated DP DAG data"
function compute_hyperdet_and_gradient_with_DAG_data!(hd::HyperDet{T,M};
    dp_table_list::Vector{Vector{T}},
    adj_dp_table_list::Vector{Vector{T}},
    T_slice_list::Vector{Vector{T}},
    adj_T_slice_list::Vector{Vector{T}},
    forward_only::Bool=false
)::Tuple{T,Vector{Vector{T}}} where {T,M}
    forward_res = compute_hyperdet_under_forward_sweep_of_DAG!(hd;
        dp_table_list=dp_table_list,
        adj_dp_table_list=adj_dp_table_list,
        T_slice_list=T_slice_list,
        adj_T_slice_list=adj_T_slice_list
    )

    backward_res = forward_only ? Vector{Vector{T}}() : compute_hyperdet_gradient_under_backward_sweep_of_DAG!(hd;
        dp_table_list=dp_table_list,
        adj_dp_table_list=adj_dp_table_list,
        T_slice_list=T_slice_list,
        adj_T_slice_list=adj_T_slice_list
    )
    # backward_res = compute_hyperdet_gradient_under_backward_sweep_of_DAG!(hd;
    #     dp_table_list=dp_table_list,
    #     adj_dp_table_list=adj_dp_table_list,
    #     T_slice_list=T_slice_list,
    #     adj_T_slice_list=adj_T_slice_list
    # )

    return (forward_res, backward_res)
end


"compute `(hyperdet_value, grad_tensor)`"
function compute_hyperdet_and_gradient(hd::HyperDet{T,M}; forward_only::Bool=false) where {T,M}
    n_filled = hd.order # filled number of physical particles (equal to the number of partons of each species)
    parton_species = M - 1 # number of parton species (free dimensions), excluding the anchored dimension recognized to be the physical index by default

    max_len = maximum(length(dp_data.subset_mask_list) for dp_data in hd.dp_data_list) # max size of subset mask list among all levels

    # preallocate DP table and adjoint DP table buffers
    dp_table_list = Vector{Vector{T}}(undef, n_filled + 1) # list of ALL DP tables. Each `dp_table_list[k+1]` is the flattened DP table at level-k
    adj_dp_table_list = Vector{Vector{T}}(undef, n_filled + 1) # list of ALL adjoint DP tables. Each `adj_dp_table_list[k]` is the flattened adjoint DP table at level-k
    for k in 1:(n_filled+1)
        dp_table_list[k] = zeros_via_calloc(T, max_len^parton_species) # preallocate all DP tables. Note: never use `[zeros_via_calloc(T, max_len^parton_species) for _ in 1:(n_filled+1)]` --- somehow it cost huge amount of memory allocations here!
        adj_dp_table_list[k] = zeros_via_calloc(T, max_len^parton_species) # preallocate all adjoint DP tables. Note: never use `[zeros_via_calloc(T, max_len^parton_species) for _ in 1:(n_filled+1)]` --- somehow it cost huge amount of memory allocations here!
    end
    dp_table_list[1][1] = one(T) # initial condition dp_0[∅,...,∅] = 1
    adj_dp_table_list[end][1] = one(T) # boundary condition `∂H/∂dp_n[[n]_2,...,[n]_M] = 1`


    # preallocate DP transition and adjoint DP transition buffers
    T_slice_list = Vector{Vector{T}}(undef, n_filled)
    adj_T_slice_list = Vector{Vector{T}}(undef, n_filled)
    for k in eachindex(T_slice_list)
        T_slice_list[k] = zeros_via_calloc(T, n_filled^parton_species) # preallocate all T_slices. Note: never use `[zeros_via_calloc(T, n_filled^parton_species) for _ in 1:n_filled]` --- somehow it cost huge amount of memory allocations here!
        adj_T_slice_list[k] = zeros_via_calloc(T, n_filled^parton_species) # preallocate all adjoint T_slices. Note: never use `[zeros_via_calloc(T, n_filled^parton_species) for _ in 1:n_filled]` --- somehow it cost huge amount of memory allocations here!
    end


    (forward_res, backward_res) = compute_hyperdet_and_gradient_with_DAG_data!(hd;
        dp_table_list=dp_table_list,
        adj_dp_table_list=adj_dp_table_list,
        T_slice_list=T_slice_list,
        adj_T_slice_list=adj_T_slice_list,
        forward_only=forward_only
    )

    return (forward_res, backward_res)
end



"add a method to directly compute hyperdet from the fusion tensor"
function compute_hyperdet_and_gradient(fusion_tensor::Array{T,M}; anchored_dim::Int=1, forward_only::Bool=false) where {T,M}
    return compute_hyperdet_and_gradient(HyperDet(fusion_tensor; anchored_dim=anchored_dim), forward_only=forward_only)
end






function run_test(; run_bench::Bool=true)
    # begin # check
    #     m = 4
    #     n = 2
    #     @show T = reshape(0:0.1:1.5, ntuple(_ -> n, m)) |> collect # test tensor
    #     @show res = compute_hyperdet_and_gradient(HyperDet(T))
    #     @assert res[1] ≈ 2.7755575615628914E-17
    # end

    begin # check
        m = 3
        n = 2
        @show T = reshape(0:0.1:0.7, ntuple(_ -> n, m)) |> collect # test tensor
        @show res = compute_hyperdet_and_gradient(HyperDet(T); forward_only=false)
        @assert res[1] ≈ -0.16
        @assert res[2] == [[0.7, -0.5, -0.3, 0.1], [0.6, -0.4, -0.2, 0.0]] # sliced gradient. The full gradient tensor reads `[0.7 -0.5; 0.6 -0.4;;; -0.3 0.1; -0.2 0.0]`
    end

    if run_bench
        m = 4
        n = 9
        T = reshape([sin(x + im * sin(x)) for x in 0:(n^m-1)], ntuple(_ -> n, m)) # test tensor

        hd = HyperDet(T)

        @time res = compute_hyperdet_and_gradient(hd; forward_only=true)
    end

    # begin
    #     # sanity_check_grad_3d(; n=3, T_type=ComplexF64)
    # end
end









end # module `Anchored_HyperDeterminant`