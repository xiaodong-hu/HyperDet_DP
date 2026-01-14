module Anchored_HyperDeterminant

using LinearAlgebra
using Combinatorics
using MLStyle
using BenchmarkTools


export HyperDet_DP_Data, Fusion_Tensor, DP_DAG_Data
export compute_hyperdet_and_gradient, compute_hyperdet_under_forward_sweep_of_DAG!, compute_hyperdet_gradient_under_backward_sweep_of_DAG!, update_hyperdet_fusion_tensor!




"""
Struct `Fusion_Tensor{T,M}` to Wrap the Fusion Tensor and Its Metadata
---
for the anchored hyperdeterminant computation. Here `T` is the element type, and `M` is ndim of the fusion tensor: **one for physical particle and the rest `(M-1)` for parton species**.
- Fields:
    - `order::Int`: tensor size for each dimension
    - `anchored_dim::Int`: default to be the first dimension
    - `fusion_tensor::AbstractArray{T,M}`: fusion tensor 
"""
struct Fusion_Tensor{T,M}
    order::Int # tensor size for each dimension
    anchored_dim::Int # default to be the first dimension

    fusion_tensor::AbstractArray{T,M}
end

"""
_Zero-Cost_ Constructor for `Fusion_Tensor{T,M}` from a _Cubic_ `fusion_tensor`
---
with specified `anchored_dim` (default to be `1`). 

Note: it is **zero-costing** since we only hold a _reference_ to the `fusion_tensor` without copying.
"""
function Fusion_Tensor(fusion_tensor::AbstractArray{T,M}; anchored_dim::Int=1) where {T,M}
    order = size(fusion_tensor, 1)
    @assert all(size(fusion_tensor) .== order) "Check Input! `fusion_tensor` must be cubic!"

    return Fusion_Tensor{T,M}(order, anchored_dim, fusion_tensor)
end


"Helper method to set the anchored dimension `anchored_dim=1` by permuting the fusion tensor (as a _zero-copy view_). We need this prepocessing for unified implementation of the DP algorithm."
function anchored_first_dimension!(fusion_tensor::AbstractArray{T,M}; anchored_dim::Int=1) where {T,M}
    if anchored_dim == 1
        return fusion_tensor
    else
        @assert 1 <= anchored_dim <= M "Check Input! `anchored_dim` must be within `1:M`."
        rest_dims = [d for d in 1:M if d != anchored_dim]
        perm = (anchored_dim, rest_dims...)

        fusion_tensor_tmp = copy(fusion_tensor) # create a copy to avoid modifying the original tensor

        return permutedims!(fusion_tensor, fusion_tensor_tmp, perm) # PermutedDimsArray(fusion_tensor, perm) # zero-copy view of the permuted tensor
    end
end


"get bitwise parity of position `pos` (for 1-based indexing)"
@inline pos_parity(pos::Int) = (pos - 1) & 1





"Type Alias for Subset Mask"
const Mask = UInt

"""
Struct `HyperDet_DP_Data` at One DP Level `k = {0,1,...,n}`
---
for the dynamic programming (DP) algorithm to compute the hyperdeterminant.
- Fields:
    - `order::Int`: tensor size for each dimension
    - `level::Int`: current DP level `k`
    - `subset_mask_list::Vector{Mask}`: list of all `subset_mask` at this level (size `2^Order`, the number of subsets of `[Order]`)
    - `subset_mask_idx_list::Vector{Int}`: list of index for each `subset_mask` (size `2^Order`)
    - `subset_mask_complement_set_list::Vector{Vector{Int}}`: list of the complement set for each `subset_mask`
    - `subset_mask_next_insertion_list::Vector{Vector{Int}}`: list of next insertion index for each `subset_mask`
"""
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
    mask_idx_list = fill(0, 1 << n) # initialize `2^n` size list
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


"fast allocation of zeroed array via `calloc` (from C library); slightly faster than julia's `zeros`"
function zeros_via_calloc(::Type{T}, dims::Integer...)::Array{T} where {T}
    ptr = Ptr{T}(Base.Libc.calloc(prod(dims), sizeof(T)))
    return unsafe_wrap(Array{T}, ptr, dims; own=true)
end




"""
Struct `DP_DAG_Data{T}` for the Directed Acyclic Graph (DAG) of the Dynamic Programming (DP) Algorithm 
---
for _forward_ and _backward_ sweeps to compute the hyperdeterminant and its gradient. 

Note: to evaluate the hyperdeterminant as well as its gradient for a collection of fixed-size and fixed-dimension fusion tensors, this struct can be **pre-constructed and reused** to avoid repeated memory allocations!

- Fields:
    - `n_filled::Int`: number of filled physical particles (equal to the number of partons of each species)
    - `parton_species::Int`: number of parton species (free dimensions), excluding the anchored dimension recognized to be the physical index by default
    - `dp_data_list::Vector{HyperDet_DP_Data}`: precomputed DP data list (useful for both forward and backward passes)
    - `dp_table_list::Vector{Vector{T}}`: list of ALL DP tables. Each `dp_table_list[k+1]` is the flattened DP table at level-k
    - `adjoint_dp_table_list::Vector{Vector{T}}`: list of ALL adjoint DP tables. Each `adjoint_dp_table_list[k+1]` is the flattened adjoint DP table at level-k
    - `T_slice_list::Vector{Vector{T}}`: list of ALL DP transitions. Each `T_slice_list[k]` is the flattened `T_slice` at level-k
    - `adjoint_T_slice_list::Vector{Vector{T}}`: list of ALL adjoint DP transitions. Each `adjoint_T_slice_list[k]` is the flattened `adj_T_slice` at level-k
"""
mutable struct DP_DAG_Data{T}
    n_filled::Int # number of filled physical particles (equal to the number of partons of each species)
    parton_species::Int # number of parton species (free dimensions), excluding the anchored dimension recognized to be the physical index by default
    dp_data_list::Vector{HyperDet_DP_Data}  # precomputed DP data list (useful for both forward and backward passes)

    dp_table_list::Vector{Vector{T}} # list of ALL DP tables. Each `dp_table_list[k+1]` is the flattened DP table at level-k
    adjoint_dp_table_list::Vector{Vector{T}} # list of ALL adjoint DP tables. Each `adjoint_dp_table_list[k+1]` is the flattened adjoint DP table at level-k
    T_slice_list::Vector{Vector{T}} # list of ALL DP transitions. Each `T_slice_list[k]` is the flattened `T_slice` at level-k
    adjoint_T_slice_list::Vector{Vector{T}} # list of ALL adjoint DP transitions. Each `adjoint_T_slice_list[k]` is the flattened `adj_T_slice` at level-k
end


function reinitialize_dp_table_list!(dp_table_list::Vector{Vector{T}}) where {T}
    for k in 2:length(dp_table_list)
        fill!(dp_table_list[k], zero(T)) # clear all DP tables except the initial condition at level-0
    end
    dp_table_list[1][1] = one(T) # initial condition dp_0[∅,...,∅] = 1 
    return nothing
end

function reinitialize_adjoint_dp_table_list!(adjoint_dp_table_list::Vector{Vector{T}}) where {T}
    for k in 1:length(adjoint_dp_table_list)-1
        fill!(adjoint_dp_table_list[k], zero(T)) # clear all adjoint DP tables except the boundary condition at level-n
    end
    adjoint_dp_table_list[end][1] = one(T) # boundary condition `∂H/∂dp_n[[n]_2,...,[n]_M] = 1`
    return nothing
end

function reinitialize_T_slice_list!(T_slice_list::Vector{Vector{T}}) where {T}
    for k in 1:length(T_slice_list)
        fill!(T_slice_list[k], zero(T)) # clear all T_slices
    end
    return nothing
end

function reinitialize_adjoint_T_slice_list!(adjoint_T_slice_list::Vector{Vector{T}}) where {T}
    for k in 1:length(adjoint_T_slice_list)
        fill!(adjoint_T_slice_list[k], zero(T)) # clear all adjoint T_slices
    end
    return nothing
end

function reinitialize_dp_DAG_data!(dp_DAG_data::DP_DAG_Data{T}) where {T}
    reinitialize_dp_table_list!(dp_DAG_data.dp_table_list)
    reinitialize_adjoint_dp_table_list!(dp_DAG_data.adjoint_dp_table_list)
    reinitialize_T_slice_list!(dp_DAG_data.T_slice_list)
    reinitialize_adjoint_T_slice_list!(dp_DAG_data.adjoint_T_slice_list)
    return nothing
end

"""
Constructor for `DP_DAG_Data`
---
Note: this will allocate a _binomial-large_ amount of memory depending on the order `n` (number of filled physical particles) of the hyperdeterminant, so it is recommended to pre-construct this object and reuse it for multiple evaluations of hyperdeterminants and gradients with the same order and dimension.
- Named Args:
    - `n_filled::Int`: number of filled physical particles (equal to the number of partons of each species)
    - `n_dims::Int`: number of dimensions of the fusion tensor (including the anchored physical dimension)
"""
function DP_DAG_Data{T}(; n_filled::Int, n_dims::Int)::DP_DAG_Data{T} where {T}
    parton_species = n_dims - 1 # number of parton species (free dimensions), excluding the anchored dimension recognized to be the physical index by default

    # precompute DP data list
    dp_data_list = build_hyperdet_dp_data_list(n_filled)

    # preallocate DP table and adjoint DP table lists, and initialize with forward/backward boundary conditions
    dp_table_list = Vector{Vector{T}}(undef, n_filled + 1)
    adjoint_dp_table_list = Vector{Vector{T}}(undef, n_filled + 1)
    @inbounds for ℓ in 0:n_filled
        len = length(dp_data_list[ℓ+1].subset_mask_list) # binomial length C(n,ℓ)
        dp_table_list[ℓ+1] = zeros_via_calloc(T, len^parton_species)
        adjoint_dp_table_list[ℓ+1] = zeros_via_calloc(T, len^parton_species)
    end
    # setup the boundary conditions
    reinitialize_dp_table_list!(dp_table_list)
    reinitialize_adjoint_dp_table_list!(adjoint_dp_table_list)

    # preallocate DP transition and adjoint DP transition buffers
    T_slice_list = Vector{Vector{T}}(undef, n_filled)
    adjoint_T_slice_list = Vector{Vector{T}}(undef, n_filled)
    for k in eachindex(T_slice_list)
        T_slice_list[k] = zeros_via_calloc(T, n_filled^parton_species) # preallocate all T_slices
        adjoint_T_slice_list[k] = zeros_via_calloc(T, n_filled^parton_species) # preallocate all adjoint T_slices. 
        # Note: list comprehension such as `[zeros_via_calloc(T, n_filled^parton_species) for _ in 1:n_filled]` somehow will cost huge amount of memory on running here!
    end
    # setup the boundary conditions
    reinitialize_T_slice_list!(T_slice_list)
    reinitialize_adjoint_T_slice_list!(adjoint_T_slice_list)


    return DP_DAG_Data(
        n_filled,
        parton_species,
        dp_data_list,
        dp_table_list,
        adjoint_dp_table_list,
        T_slice_list,
        adjoint_T_slice_list
    )
end


"Generated forward sweep for generic M ≥ 3 (fills dp_table_list and T_slice_list)."
@generated function _compute_hyperdet_under_forward_sweep_of_DAG_generic!(
    ft::Fusion_Tensor{T,M};
    dp_DAG_data::DP_DAG_Data{T}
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

    # dp_state_idx = i2 + (i3-1)*len_curr + (i4-1)*len_curr*len_curr + ...
    dp_state_idx_expr = :(i2)
    stride = :(len_curr)
    for d in 3:M
        dp_state_idx_expr = :($dp_state_idx_expr + ($(i_sym(d)) - 1) * $stride)
        stride = :($stride * len_curr)
    end

    # dp_state_idx_next = new_i2 + (new_i3-1)*len_next + (new_i4-1)*len_next*len_next + ...
    dp_state_idx_next_expr = :(new_i2)
    stride = :(len_next)
    for d in 3:M
        dp_state_idx_next_expr = :($dp_state_idx_next_expr + ($(new_i_sym(d)) - 1) * $stride)
        stride = :($stride * len_next)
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
        fusion_tensor = anchored_first_dimension!(ft.fusion_tensor; anchored_dim=ft.anchored_dim) # anchor the dimension for the fusion tensor and allocate a copy

        n_filled = dp_DAG_data.n_filled
        parton_species = dp_DAG_data.parton_species
        dp_table_list = dp_DAG_data.dp_table_list
        adjoint_dp_table_list = dp_DAG_data.adjoint_dp_table_list
        T_slice_list = dp_DAG_data.T_slice_list

        # # ensure the initial condition `dp_0[∅,...,∅]=1` and `adjoint_dp_n[∅,...,∅]=1` for correct reuse of preallocated `dp_table_list`
        # reinitialize_dp_table_list!(dp_table_list)
        # reinitialize_adjoint_dp_table_list!(adjoint_dp_table_list)

        reinitialize_dp_DAG_data!(dp_DAG_data) # clear all DP tables and T_slices before use

        @inbounds for k in 1:n_filled
            dp_data = dp_DAG_data.dp_data_list[k]
            subset_mask_list = dp_data.subset_mask_list
            complement_set_lists = dp_data.subset_mask_complement_set_list
            insertion_idx_lists = dp_data.subset_mask_next_insertion_list

            dp_data_next = dp_DAG_data.dp_data_list[k+1]
            len_curr = length(subset_mask_list) # C(n,k-1)
            len_next = length(dp_data_next.subset_mask_list) # C(n,k)

            copyto!(T_slice_list[k], $slice_view)
            # fill!(dp_table_list[k+1], zero(T)) # clear the next DP table to be filled (although it is already zeroed, but just to be safe here)

            $loops_block
        end

        first(dp_table_list[end])
    end
end


"""
DP Alogirithm to Compute the Hyperdeterminant of `Fusion_Tensor{T,M}`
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
function compute_hyperdet_under_forward_sweep_of_DAG!(
    ft::Fusion_Tensor{T,M};
    dp_DAG_data::DP_DAG_Data{T}
)::T where {T,M}
    # n_filled = dp_DAG_data.n_filled
    # parton_species = dp_DAG_data.parton_species
    # dp_table_list = dp_DAG_data.dp_table_list
    # T_slice_list = dp_DAG_data.T_slice_list
    # adj_dp_table_list = dp_DAG_data.adjoint_dp_table_list
    # adj_T_slice_list = dp_DAG_data.adjoint_T_slice_list

    forward_res::T = MLStyle.@match M begin
        1 => first(ft.fusion_tensor) # trivial case when fusion tensor only have one single physical dimension
        2 => det(ft.fusion_tensor)  # matrix determinant for 2D tensor
        # 3 => begin
        #     @inbounds for k in 1:n_filled
        #         dp_data = dp_DAG_data.dp_data_list[k] # current DP data at level-k
        #         subset_mask_list = dp_data.subset_mask_list
        #         complement_set_lists = dp_data.subset_mask_complement_set_list
        #         insertion_idx_lists = dp_data.subset_mask_next_insertion_list

        #         dp_data_next = dp_DAG_data.dp_data_list[k+1]
        #         len_curr = length(subset_mask_list) # binomial length C(n,k)
        #         len_next = length(dp_data_next.subset_mask_list) # binomial length C(n,k+1)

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

        #                     dp_state_idx = @fastmath i2 + (i3 - 1) * len_curr # linear index for DP state at level-k 
        #                     # dp_val = dp_table[dp_state_idx]
        #                     dp_val = dp_table_list[k][dp_state_idx] # node value at level-k (already built and stored)

        #                     for (pos_2, j_2) in enumerate(complement_set_2)
        #                         new_i2 = insertion_idx_list_2[pos_2]
        #                         parity_2 = pos_parity(pos_2)

        #                         T_slice_idx = @fastmath j_2 + (j_3 - 1) * n_filled # linear index for DP transition
        #                         dp_val_next = @fastmath T_slice_list[k][T_slice_idx] * dp_val # Never use `dp_val_next = @fastmath fusion_tensor[fusion_tensor_idx] * dp_val`. It will somehow allocate huge amount of memory here!

        #                         dp_state_idx_next = @fastmath new_i2 + (new_i3 - 1) * len_next # linear index for DP state at level-(k+1)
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
        #         dp_data = dp_DAG_data.dp_data_list[k] # current DP data at level-k
        #         subset_mask_list = dp_data.subset_mask_list
        #         complement_set_lists = dp_data.subset_mask_complement_set_list
        #         insertion_idx_lists = dp_data.subset_mask_next_insertion_list

        #         dp_data_next = dp_DAG_data.dp_data_list[k+1]
        #         len_curr = length(subset_mask_list) # binomial length C(n,k)
        #         len_next = length(dp_data_next.subset_mask_list) # binomial length C(n,k+1)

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

        #                             dp_state_idx = @fastmath i2 + (i3 - 1) * len_curr + (i4 - 1) * len_curr^2 # linear index for DP state at level-k 
        #                             dp_val = dp_table_list[k][dp_state_idx] # node value at level-k (already built and stored)

        #                             for (pos_2, j_2) in enumerate(complement_set_2)
        #                                 new_i2 = insertion_idx_list_2[pos_2]
        #                                 parity_2 = pos_parity(pos_2)

        #                                 T_slice_idx = @fastmath j_2 + (j_3 - 1) * n_filled + (j_4 - 1) * n_filled^2 # linear index for DP transition
        #                                 dp_val_next = @fastmath T_slice_list[k][T_slice_idx] * dp_val # Never use `dp_val_next = @fastmath fusion_tensor[fusion_tensor_idx] * dp_val`. It will somehow allocate huge amount of memory here!

        #                                 dp_state_idx_next = @fastmath new_i2 + (new_i3 - 1) * len_next + (new_i4 - 1) * len_next^2 # linear index for DP state at level-(k+1)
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
        _ => _compute_hyperdet_under_forward_sweep_of_DAG_generic!(ft; dp_DAG_data=dp_DAG_data)
    end

    return forward_res
end


"""
Compute Gradient of Hyperdeterminant `Fusion_Tensor{T,M}` under Backward Sweep of DP DAG
---
of `ndims=M` with anchored dimension `anchored_dim=1` by default.

See my notes for detailed derivation of the backward sweep algorithm.

- Args:
    - `ft::Fusion_Tensor{T,M}`: fusion tensor to compute the hyperdeterminant gradient for
    - `dp_DAG_data::DP_DAG_Data{T}`: precomputed DP DAG data for forward and backward sweeps
    - `fusion_tensor_gradient::Union{Nothing,Vector{T}}`: optional preallocated gradient vector to store the result. If `nothing` is provided, a new gradient vector will be allocated internally.
- Returns:
    - `grad::Vector{T}`: the _flattened_ gradient vector of the hyperdeterminant with respect to the fusion tensor entries. **Note: our flatten order is to keep the first physical dimension fixed, and then flatten the residual parton dimensions**, i.e., `grad[idx]` corresponds to `∂H/∂T[i,j_2,...,j_M]` where `idx = i + (j_2-1)*n_filled + (j_3-1)*n_filled^2 + ... + (j_M-1)*n_filled^(M-1)`.
"""
function compute_hyperdet_gradient_under_backward_sweep_of_DAG!(
    ft::Fusion_Tensor{T,M};
    dp_DAG_data::DP_DAG_Data{T},
    fusion_tensor_gradient::Union{Nothing,Vector{T}}=nothing
)::Vector{T} where {T,M}
    # n_filled = dp_DAG_data.n_filled
    # parton_species = dp_DAG_data.parton_species
    # dp_table_list = dp_DAG_data.dp_table_list
    # T_slice_list = dp_DAG_data.T_slice_list
    # adj_dp_table_list = dp_DAG_data.adjoint_dp_table_list
    # adj_T_slice_list = dp_DAG_data.adjoint_T_slice_list

    for k in eachindex(dp_DAG_data.adjoint_T_slice_list)
        fill!(dp_DAG_data.adjoint_T_slice_list[k], zero(T))
    end

    backward_res = MLStyle.@match M begin
        1 => error("backward sweep is ill-defined for M=1 case")
        # 2 => begin
        #     @inbounds for k in n_filled:-1:1
        #         dp_data = dp_DAG_data.dp_data_list[k]
        #         subset_mask_list = dp_data.subset_mask_list
        #         complement_set_lists = dp_data.subset_mask_complement_set_list
        #         insertion_idx_lists = dp_data.subset_mask_next_insertion_list

        #         dp_data_next = dp_DAG_data.dp_data_list[k+1]
        #         len_curr = length(subset_mask_list) # binomial length C(n,k)
        #         len_next = length(dp_data_next.subset_mask_list) # binomial length C(n,k+1)

        #         dp_table = dp_table_list[k] # dp table at level k (already built during forward pass)
        #         T_slice = T_slice_list[k] # in our convention `T_slice_list[k]` corresponds to the fusion tensor slice `T[k+1,j_2,...,j_M]` (already built during forward pass)

        #         adj_dp_table = adj_dp_table_list[k]
        #         adj_dp_table_next = adj_dp_table_list[k+1]
        #         adj_T_slice = adj_T_slice_list[k]

        #         for (i2, _) in enumerate(subset_mask_list)
        #             complement_set_2 = complement_set_lists[i2]
        #             insertion_idx_list_2 = insertion_idx_lists[i2]

        #             dp_state_idx = i2 # linear index for DP state at level-k 

        #             dp_val = dp_table[dp_state_idx] # node value at level-k 
        #             for (pos_2, j_2) in enumerate(complement_set_2)
        #                 new_i2 = insertion_idx_list_2[pos_2]
        #                 parity_2 = pos_parity(pos_2)

        #                 dp_state_idx_next = new_i2 # linear index for DP state at level-(k+1)
        #                 adj_dp_val_next = adj_dp_table_next[dp_state_idx_next]

        #                 T_slice_idx = j_2 # linear index for DP transition
        #                 adj_dp_val = @fastmath T_slice[T_slice_idx] * adj_dp_val_next

        #                 adj_T_slice_value = @fastmath dp_val * adj_dp_val_next
        #                 if iszero(parity_2)
        #                     adj_dp_table[dp_state_idx] += adj_dp_val
        #                     adj_T_slice[T_slice_idx] += adj_T_slice_value
        #                 else
        #                     adj_dp_table[dp_state_idx] -= adj_dp_val
        #                     adj_T_slice[T_slice_idx] -= adj_T_slice_value
        #                 end
        #             end
        #         end
        #     end
        #     adj_T_slice_list # extract gradient slices
        # end
        # 3 => begin
        #     @inbounds for k in n_filled:-1:1
        #         dp_data = dp_DAG_data.dp_data_list[k]
        #         subset_mask_list = dp_data.subset_mask_list
        #         complement_set_lists = dp_data.subset_mask_complement_set_list
        #         insertion_idx_lists = dp_data.subset_mask_next_insertion_list

        #         dp_data_next = dp_DAG_data.dp_data_list[k+1]
        #         len_curr = length(subset_mask_list) # binomial length C(n,k)
        #         len_next = length(dp_data_next.subset_mask_list) # binomial length C(n,k+1)

        #         dp_table = dp_table_list[k] # dp table at level k (already built during forward pass)
        #         T_slice = T_slice_list[k] # in our convention `T_slice_list[k]` corresponds to the fusion tensor slice `T[k+1,j_2,...,j_M]` (already built during forward pass)

        #         adj_dp_table = adj_dp_table_list[k]
        #         adj_dp_table_next = adj_dp_table_list[k+1]
        #         adj_T_slice = adj_T_slice_list[k]

        #         for (i3, _) in enumerate(subset_mask_list)
        #             complement_set_3 = complement_set_lists[i3]
        #             insertion_idx_list_3 = insertion_idx_lists[i3]
        #             for (pos_3, j_3) in enumerate(complement_set_3)
        #                 new_i3 = insertion_idx_list_3[pos_3]
        #                 parity_3 = pos_parity(pos_3)

        #                 for (i2, _) in enumerate(subset_mask_list)
        #                     complement_set_2 = complement_set_lists[i2]
        #                     insertion_idx_list_2 = insertion_idx_lists[i2]

        #                     dp_state_idx = @fastmath i2 + (i3 - 1) * len_curr # linear index for DP state at level-k 

        #                     dp_val = dp_table[dp_state_idx] # node value at level-k 
        #                     for (pos_2, j_2) in enumerate(complement_set_2)
        #                         new_i2 = insertion_idx_list_2[pos_2]
        #                         parity_2 = pos_parity(pos_2)

        #                         dp_state_idx_next = @fastmath new_i2 + (new_i3 - 1) * len_next # linear index for DP state at level-(k+1)
        #                         adj_dp_val_next = adj_dp_table_next[dp_state_idx_next]

        #                         T_slice_idx = @fastmath j_2 + (j_3 - 1) * n_filled # linear index for DP transition
        #                         adj_dp_val = @fastmath T_slice[T_slice_idx] * adj_dp_val_next

        #                         adj_T_slice_value = @fastmath dp_val * adj_dp_val_next
        #                         if iszero(parity_2 ⊻ parity_3)
        #                             adj_dp_table[dp_state_idx] += adj_dp_val
        #                             adj_T_slice[T_slice_idx] += adj_T_slice_value
        #                         else
        #                             adj_dp_table[dp_state_idx] -= adj_dp_val
        #                             adj_T_slice[T_slice_idx] -= adj_T_slice_value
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
        #         dp_data = dp_DAG_data.dp_data_list[k]
        #         subset_mask_list = dp_data.subset_mask_list
        #         complement_set_lists = dp_data.subset_mask_complement_set_list
        #         insertion_idx_lists = dp_data.subset_mask_next_insertion_list

        #         dp_data_next = dp_DAG_data.dp_data_list[k+1]
        #         len_curr = length(subset_mask_list) # binomial length C(n,k)
        #         len_next = length(dp_data_next.subset_mask_list) # binomial length C(n,k+1)

        #         dp_table = dp_table_list[k] # dp table at level k (already built during forward pass)
        #         T_slice = T_slice_list[k] # in our convention `T_slice_list[k]` corresponds to the fusion tensor slice `T[k+1,j_2,...,j_M]` (already built during forward pass)

        #         adj_dp_table = adj_dp_table_list[k]
        #         adj_dp_table_next = adj_dp_table_list[k+1]
        #         adj_T_slice = adj_T_slice_list[k]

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

        #                             dp_state_idx = @fastmath i2 + (i3 - 1) * len_curr + (i4 - 1) * len_curr * len_curr # linear index for DP state at level-k 

        #                             dp_val = dp_table[dp_state_idx] # node value at level-k 
        #                             for (pos_2, j_2) in enumerate(complement_set_2)
        #                                 new_i2 = insertion_idx_list_2[pos_2]
        #                                 parity_2 = pos_parity(pos_2)

        #                                 dp_state_idx_next = @fastmath new_i2 + (new_i3 - 1) * len_next + (new_i4 - 1) * len_next * len_next # linear index for DP state at level-(k+1)
        #                                 adj_dp_val_next = adj_dp_table_next[dp_state_idx_next]

        #                                 T_slice_idx = @fastmath j_2 + (j_3 - 1) * n_filled + (j_4 - 1) * n_filled * n_filled # linear index for DP transition
        #                                 adj_dp_val = @fastmath T_slice[T_slice_idx] * adj_dp_val_next

        #                                 adj_T_slice_value = @fastmath dp_val * adj_dp_val_next
        #                                 if iszero(parity_2 ⊻ parity_3)
        #                                     adj_dp_table[dp_state_idx] += adj_dp_val
        #                                     adj_T_slice[T_slice_idx] += adj_T_slice_value
        #                                 else
        #                                     adj_dp_table[dp_state_idx] -= adj_dp_val
        #                                     adj_T_slice[T_slice_idx] -= adj_T_slice_value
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
        _ => _compute_hyperdet_gradient_under_backward_sweep_of_DAG_generic!(ft; dp_DAG_data=dp_DAG_data, fusion_tensor_gradient=fusion_tensor_gradient)
    end

    return backward_res
end

"""
Core Function to Compute Hyperdeterminant and Its Gradient by Providing the Precomputed `dp_DAG_data`
---
via forward and backward sweeping of the DAG constructed from DP.
- Args:
    - `ft::Fusion_Tensor{T,M}`: fusion tensor to compute the hyperdeterminant and gradient for
    - `dp_DAG_data::DP_DAG_Data{T}`: precomputed DP DAG data for forward and backward sweeps
- Returns:
    - `(hyperdet::T, gradient::Vector{T})`: a tuple of hyperdeterminant value and its _flattened_ gradient vector. **Note: our flatten order is to keep the first physical dimension fixed, and then flatten the residual parton dimensions**, i.e., `gradient[idx]` corresponds to `∂H/∂T[i,j_2,...,j_M]` where `idx = i + (j_2-1)*n_filled + (j_3-1)*n_filled^2 + ... + (j_M-1)*n_filled^(M-1)`.
"""
function compute_hyperdet_and_gradient(ft::Fusion_Tensor{T,M}, dp_DAG_data::DP_DAG_Data{T}; fusion_tensor_gradient::Union{Nothing,Vector{T}}=nothing)::Tuple{T,Vector{T}} where {T,M}
    anchored_first_dimension!(ft.fusion_tensor; anchored_dim=ft.anchored_dim) # anchor the dimension for the fusion tensor and allocate a copy

    # Forward Sweeping: compute node values
    forward_res = compute_hyperdet_under_forward_sweep_of_DAG!(ft; dp_DAG_data=dp_DAG_data)


    # Backward Sweeping: compute adjoint node values
    backward_res = compute_hyperdet_gradient_under_backward_sweep_of_DAG!(ft; dp_DAG_data=dp_DAG_data, fusion_tensor_gradient=fusion_tensor_gradient)

    return forward_res, backward_res
end

"""
Core Function to Compute Hyperdeterminant and Its Gradient by Internally Constructing the `dp_DAG_data`
---
via forward and backward sweeping of the DAG constructed from DP. 

Note: Multiple calls to this function (for fixed-size fusion tensor) for large system is NOT recommended, as the construction of the `dp_DAG_data` is already quite memory expensive (binomial large).
- Args:
    - `ft::Fusion_Tensor{T,M}`: fusion tensor to compute the hyperdeterminant and gradient for
- Returns:
    - `(hyperdet::T, gradient::Vector{T})`: a tuple of hyperdeterminant value and its _flattened_ gradient vector. **Note: our flatten order is to keep the first physical dimension fixed, and then flatten the residual parton dimensions**, i.e., `gradient[idx]` corresponds to `∂H/∂T[i,j_2,...,j_M]` where `idx = i + (j_2-1)*n_filled + (j_3-1)*n_filled^2 + ... + (j_M-1)*n_filled^(M-1)`.
"""
function compute_hyperdet_and_gradient(ft::Fusion_Tensor{T,M}; fusion_tensor_gradient::Union{Nothing,Vector{T}}=nothing)::Tuple{T,Vector{T}} where {T,M}
    n_filled = size(ft.fusion_tensor, ft.anchored_dim)
    dp_DAG_data = DP_DAG_Data{T}(; n_filled=n_filled, n_dims=M)
    return compute_hyperdet_and_gradient(ft, dp_DAG_data; fusion_tensor_gradient=fusion_tensor_gradient)
end


""" 
Generated Backward Sweep for Generic `M ≥ 3`
---
by filling in `adj_dp_table_list` and `adj_T_slice_list` of `dp_DAG_data`.
- Named Args:
    - `ft::Fusion_Tensor{T,M}`: fusion tensor to compute the hyperdeterminant gradient for
    - `dp_DAG_data::DP_DAG_Data{T}`: precomputed DP DAG data for forward and backward sweeps
    - `fusion_tensor_gradient::Union{Nothing,Vector{T}}`: optional preallocated gradient vector to store the result. If `nothing` is provided, a new gradient vector will be allocated internally.
- Returns:
    - `grad::Vector{T}`: the _flattened_ gradient vector of the hyperdeterminant with respect to the fusion tensor entries. **Note: our flatten order is to keep the first physical dimension fixed, and then flatten the residual parton dimensions**, i.e., `grad[idx]` corresponds to `∂H/∂T[i,j_2,...,j_M]` where `idx = i + (j_2-1)*n_filled + (j_3-1)*n_filled^2 + ... + (j_M-1)*n_filled^(M-1)`.
"""
@generated function _compute_hyperdet_gradient_under_backward_sweep_of_DAG_generic!(
    ft::Fusion_Tensor{T,M};
    dp_DAG_data::DP_DAG_Data{T},
    fusion_tensor_gradient::Union{Nothing,Vector{T}}=nothing
)::Vector{T} where {T,M}
    M >= 2 || error("M must be ≥ 2")

    i_sym(d) = Symbol("i$(d)")
    pos_sym(d) = Symbol("pos_$(d)")
    j_sym(d) = Symbol("j_$(d)")
    new_i_sym(d) = Symbol("new_i$(d)")
    parity_sym(d) = Symbol("parity_$(d)")

    complement_set_sym(d) = Symbol("complement_set_$(d)")
    insertion_idx_list_sym(d) = Symbol("insertion_idx_list_$(d)")

    # dp_state_idx = i2 + (i3-1)*len_curr + (i4-1)*len_curr^2 + ...
    dp_state_idx_expr = :(i2)
    for d in 3:M
        dp_state_idx_expr = :($dp_state_idx_expr + ($(i_sym(d)) - 1) * len_curr^($(d - 2)))
    end

    # dp_state_idx_next = new_i2 + (new_i3-1)*len_next + (new_i4-1)*len_next^2 + ...
    dp_state_idx_next_expr = :(new_i2)
    for d in 3:M
        dp_state_idx_next_expr = :($dp_state_idx_next_expr + ($(new_i_sym(d)) - 1) * len_next^($(d - 2)))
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
                adj_dp_val_next = adj_dp_table_next[dp_state_idx_next]

                T_slice_idx = @fastmath $T_slice_idx_expr
                adj_dp_val = @fastmath T_slice[T_slice_idx] * adj_dp_val_next
                adj_T_slice_value = @fastmath dp_val * adj_dp_val_next

                if iszero($parity_expr)
                    adj_dp_table[dp_state_idx] += adj_dp_val
                    adj_T_slice[T_slice_idx] += adj_T_slice_value
                else
                    adj_dp_table[dp_state_idx] -= adj_dp_val
                    adj_T_slice[T_slice_idx] -= adj_T_slice_value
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
        fusion_tensor = anchored_first_dimension!(ft.fusion_tensor; anchored_dim=ft.anchored_dim) # anchor the dimension for the fusion tensor and allocate a copy

        n_filled = dp_DAG_data.n_filled
        parton_species = dp_DAG_data.parton_species
        dp_table_list = dp_DAG_data.dp_table_list
        T_slice_list = dp_DAG_data.T_slice_list
        adj_dp_table_list = dp_DAG_data.adjoint_dp_table_list
        adj_T_slice_list = dp_DAG_data.adjoint_T_slice_list

        @inbounds for k in n_filled:-1:1
            dp_data = dp_DAG_data.dp_data_list[k]
            subset_mask_list = dp_data.subset_mask_list
            complement_set_lists = dp_data.subset_mask_complement_set_list
            insertion_idx_lists = dp_data.subset_mask_next_insertion_list

            dp_data_next = dp_DAG_data.dp_data_list[k+1]
            len_curr = length(subset_mask_list) # C(n,k)
            len_next = length(dp_data_next.subset_mask_list) # C(n,k+1

            dp_table = dp_table_list[k]
            T_slice = T_slice_list[k]

            adj_dp_table = adj_dp_table_list[k]
            adj_dp_table_next = adj_dp_table_list[k+1]

            adj_T_slice = adj_T_slice_list[k]

            # clear adjoint buffers to be filled (although they are already zeroed, but just to be safe here)
            # fill!(adj_dp_table_list[k], zero(T))
            # fill!(adj_T_slice_list[k], zero(T))

            $loops_block

            # (adj_dp_table_next, adj_dp_table) = (adj_dp_table, adj_dp_table_next) # swap buffers pointers to avoid memory allocation. We do not need to store adjoint DP tables at all levels, only need two buffers to alternate
        end

        # flatten `adj_T_slice_list` into a single gradient vector
        # our flatten order is to keep the first physical dimension fixed, and then flatten the residual parton dimensions
        # i.e., `grad[idx]` corresponds to `∂H/∂T[i,j_2,...,j_M]` where `idx = i + (j_2-1)*n_filled + (j_3-1)*n_filled^2 + ... + (j_M-1)*n_filled^(M-1)
        fusion_tensor_len = length(fusion_tensor)
        if isnothing(fusion_tensor_gradient)
            fusion_tensor_gradient = Vector{T}(undef, fusion_tensor_len)
        end
        n_params_per_phys_dim = n_filled^parton_species

        for phys_idx in 1:n_filled
            # copyto!(fusion_tensor_gradient, (phys_idx - 1) * n_params_per_phys_dim + 1, adj_T_slice_list[phys_idx], 1, n_params_per_phys_dim) # copy each physical slice's gradient into the preallocated gradient vector
            @inbounds @simd for p in 1:n_params_per_phys_dim
                fusion_tensor_gradient[(phys_idx-1)*n_params_per_phys_dim+p] = adj_T_slice_list[phys_idx][p]
            end
        end

        fusion_tensor_gradient
    end
end


"""
Compare Analytic Gradient with Finite-Difference Gradient for Sanity Check
---
Here analytic gradient is computed via perturbing the fusion tensor entries one by one and evaluating the hyperdeterminant values accordingly, using `compute_hyperdet_under_forward_sweep_of_DAG!()`.
"""
function gradient_sanity_check(fusion_tensor::Array{T,M}; ε::T=1.0E-6) where {T,M}
    fusion_tensor_plus = similar(fusion_tensor)
    fusion_tensor_minus = similar(fusion_tensor)


    phys_len = size(fusion_tensor, 1)
    parton_species = M - 1
    n_filled = size(fusion_tensor, 2) # assuming all parton dimensions have the same length
    @assert all(size(fusion_tensor, d) == n_filled for d in 2:M)
    parton_slice_len = n_filled^parton_species


    finite_diff_gradient = Vector{T}(undef, phys_len * parton_slice_len)

    # Cartesian indices for the parton subspace (dims 2..M)
    parton_axes = ntuple(_ -> 1:n_filled, parton_species)
    parton_cartesian_indices = CartesianIndices(parton_axes)  # size = n_filled^(M-1)

    dp_DAG_data = DP_DAG_Data{T}(; n_filled=n_filled, n_dims=M)
    for phys_idx in 1:phys_len
        idx_base = (phys_idx - 1) * parton_slice_len
        for (p, indices) in enumerate(parton_cartesian_indices)
            perturb_idx = idx_base + p # this matches our flattening order `reduce(vcat, backward_res_raw)`

            # copy original fusion tensor
            copyto!(fusion_tensor_plus, fusion_tensor)
            copyto!(fusion_tensor_minus, fusion_tensor)

            # Perturb the intended entry T[phys_idx, j2, j3, ...]
            fusion_tensor_plus[phys_idx, indices.I...] += ε
            fusion_tensor_minus[phys_idx, indices.I...] -= ε

            hyperdet_plus = compute_hyperdet_under_forward_sweep_of_DAG!(Fusion_Tensor(fusion_tensor_plus); dp_DAG_data=dp_DAG_data)
            hyperdet_minus = compute_hyperdet_under_forward_sweep_of_DAG!(Fusion_Tensor(fusion_tensor_minus); dp_DAG_data=dp_DAG_data)

            finite_diff_gradient[perturb_idx] = (hyperdet_plus - hyperdet_minus) / (2ε)
        end
    end

    return finite_diff_gradient
end



function run_test(; run_bench::Bool=true)
    begin # check
        m = 4
        n = 2
        T = reshape(0:0.1:1.5, ntuple(_ -> n, m)) |> collect # test tensor
        @show res = compute_hyperdet_and_gradient(Fusion_Tensor(T))
        @assert res[1] ≈ 2.7755575615628914E-17

        finite_diff_gradient = gradient_sanity_check(T; ε=1.0E-6)
        @show norm(res[2] - finite_diff_gradient)
    end

    begin # check
        m = 3
        n = 2
        T = reshape(0:0.1:0.7, ntuple(_ -> n, m)) |> collect # test tensor

        @show res = compute_hyperdet_and_gradient(Fusion_Tensor(T))
        @assert res[1] ≈ -0.16
        @assert res[2] == [0.7, -0.5, -0.3, 0.1, 0.6, -0.4, -0.2, 0.0] # flattened parton-sliced gradient. The full gradient tensor reads `[0.7 -0.5; 0.6 -0.4;;; -0.3 0.1; -0.2 0.0]`

        finite_diff_gradient = gradient_sanity_check(T; ε=1.0E-6)
        @show norm(res[2] - finite_diff_gradient)
    end

    if run_bench
        m = 4
        n = 9
        # T = reshape([sin(x + im * sin(x)) for x in 0:(n^m-1)], ntuple(_ -> n, m)) # test tensor
        T = randn(ComplexF64, ntuple(_ -> n, m)) # random test tensor
        # normalize fusion tensor
        T ./= norm(T)
        ft = Fusion_Tensor(T)
        @time res = compute_hyperdet_and_gradient(ft;)
    end
end


end # module `Anchored_HyperDeterminant`
