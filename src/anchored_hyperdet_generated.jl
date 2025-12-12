module Anchored_HyperDeterminant

using LinearAlgebra, MLStyle
using BenchmarkTools

export HyperDet, DP_Data, compute_hyperdet


"helper method to convert integer to `bitmask::UInt`"
@inline _to_bits(x::Int)::UInt = one(UInt) << (x - 1) # also handle for x < 0
"helper method to check if element `e` is in the mask"
@inline _has(mask::UInt, e::Int) = (mask & _to_bits(e)) != 0


"""
Build ALL k-subsets of `[n]≡{1..n}` in _Lexicographical order_, Encoded as List of _Bitmasks_ 
---
For each subset `[k]≡{e_1,...,e_k} ⊂ [n]`, the bitmask is defined by setting the i-th bit to 1 if `i ∈ {e_1, e_2, ..., e_k}`, and 0 otherwise. This can be encoded as `∑_{i=1} 2^{e_i-1}`, or `∑_{i=1} (one(UInt) << (e_i - 1)) ∈ UInt`.

- Named Args:
    - `order::Int`: the tensor order (the size of the full set `[n]`)
    - `level::Int`: the k-subset length `k`
- Returns:
    - `subset_mask_list::Vector{UInt}`: the list of k-subset bitmasks

The construction is implemented with a **DFS/backtracking** generator:
> Basically, at entry `_rec(pos, last)`, it fixes the first `pos-1` entries of the _partial subset_ of the k-subset `partial_subset` (which is stored in values, not in bits), such that `1 ≤ partial_subset[1] < partial_subset[2] < … < partial_subset[pos-1] ≤ n`, with `last = partial_subset[pos-1]` (or `last = 0` if `pos == 1`). We then recursively call this method to fill the next entry `partial_subset[pos]` with all possible choices from `{last+1, last+2, ..., n-(k-pos)}`.

"""
function _build_subset_mask_list(; order::Int, level::Int)::Vector{UInt}
    @assert 0 <= level <= order "Check Input: Invalid k-subset length! The level must be between 0 and `order`=$order."
    subset_mask_list = Vector{UInt}()
    sizehint!(subset_mask_list, binomial(order, level)) # preallocate space

    # the **DFS/backtracking** generator
    partial_subset = Vector{Int}(undef, level) # holds the current partial subset of the k-subset, as values (not bits)
    function _rec(pos::Int, last::Int)
        if pos <= level
            # recursive case: after picking `e` at position `pos`, there must remain _at least_ `(level-pos)` number of larger elements to fill the remaining positions `pos+1,pos+1,...,level` for construction of the ascending-ordered k-subset. This fact bound the largest possible choice of `e` at position `pos` to be `order-(level-pos)`.
            @inbounds for e in (last+1):(order-(level-pos))
                partial_subset[pos] = e
                _rec(pos + 1, e)
            end
        else
            # base case: when `pos == level+1`, list `partial_subset` already contains a full increasingly-ordered k-subset. So we directly build its bitmask by OR-ing each element, and push the resulting mask to the list
            mask = zero(UInt)
            @inbounds for j in 1:level
                mask |= _to_bits(partial_subset[j]) # set the j-th bit with bitwise OR operation
            end
            push!(subset_mask_list, mask)
        end
    end

    if level == 0
        push!(subset_mask_list, zero(UInt))
    else
        _rec(1, 0)
    end

    return subset_mask_list
end



function _build_mask_to_index_map(; subset_mask_list::Vector{UInt})::Dict{UInt,Int}
    mask_to_index_map = Dict{UInt,Int}()
    for (i, mask) in enumerate(subset_mask_list)
        mask_to_index_map[mask] = i
    end
    return mask_to_index_map
end


"""
Build the Complement Subset `[n]/[k]` for a Given k-subset Mask `bitmask([k])` in _Ascending Order_
---
Here for future usage (see `compute_hyperdet()`), we store the _value_ of each element `j ∈ [n]/[k]` in the complement set, rather than storing the bitmask.

- Named Args:
    - `order::Int`: the tensor order (the size of the full set `[n]`)
    - `subset_mask::UInt`: the k-subset mask
"""
function _build_complement_subset(; order::Int, subset_mask::UInt)::Vector{Int}
    ordered_complement_subset_mask_list = Vector{Int}()
    sizehint!(ordered_complement_subset_mask_list, order - count_ones(subset_mask)) # preallocate space
    @inbounds for e in 1:order
        if !_has(subset_mask, e)
            push!(ordered_complement_subset_mask_list, e) # store value only
        end
    end
    return ordered_complement_subset_mask_list
end


# build once per level k
function _build_mask_to_index_table(n::Int, masks::Vector{UInt})::Vector{Int}
    table = fill(0, 1 << n) # size 2^n, initialized to zero
    @inbounds for (i, m) in enumerate(masks)
        table[Int(m)+1] = i # +1 for 1-based indexing
    end
    return table
end


struct DP_Data
    dim::Int # tensor ndims
    order::Int # tensor size for each dimension (assume cubic)
    level::Int # current level k
    subset_mask_list::Vector{UInt}
    mask_to_index_table::Vector{Int} # the dense vector table `mask -> index of subset_mask_list`. Here we choose to use vector rather than dictionary because indexing is always faster than dictionary lookup (due to hashing overhead), in particular for deep hot loops when evaluating hyperdeterminants!
    complement_subset_list::Vector{Vector{Int}} # pre-compute the complement subsets for each k-subset
    insertion_next_index_list::Vector{Vector{Int}}  # pre-compute the insertion indices for level `k -> k+1`
end


"build subset_mask_list, mask_to_index_table and complements for one level"
function _build_dp_level(dim::Int, order::Int, level::Int)
    subset_mask_list = _build_subset_mask_list(order=order, level=level)
    mask_to_index_table = _build_mask_to_index_table(order, subset_mask_list)

    comps = Vector{Vector{Int}}(undef, length(subset_mask_list))
    @inbounds for (i, mask) in enumerate(subset_mask_list)
        comps[i] = _build_complement_subset(order=order, subset_mask=mask)
    end

    return subset_mask_list, mask_to_index_table, comps
end


"""
Build the Full List of DP_Data for ALL k = 0,1,...,n
---
Note: level 0 represents the initial state A₀[∅,∅,...,∅] = 1.
"""
function _build_DP_data_list(; dim::Int, order::Int)
    dp_data_list = Vector{DP_Data}(undef, order + 1)  # levels 0..n

    # --- build top level k = n first (no insertion map needed upstream) ---
    level = order
    subset_mask_list, mask_to_index_table, comps =
        _build_dp_level(dim, order, level)

    # at the final level, insertion maps are never used; fill with empty vectors
    empty_ins = [Int[] for _ in subset_mask_list]

    dp_data_list[level+1] = DP_Data(
        dim, order, level,
        subset_mask_list,
        mask_to_index_table,
        comps,
        empty_ins,
    )

    # --- build levels k = n-1, n-2, ..., 0, using level k+1’s index table ---
    @inbounds for level in (order-1):-1:0
        subset_mask_list, mask_to_index_table, comps =
            _build_dp_level(dim, order, level)

        next_dp = dp_data_list[level+2]  # level k+1

        ins = Vector{Vector{Int}}(undef, length(subset_mask_list))
        @inbounds for (I, mask) in enumerate(subset_mask_list)
            comp = comps[I]
            v = Vector{Int}(undef, length(comp))
            for (pos, j) in enumerate(comp)
                new_mask = mask | _to_bits(j)
                v[pos] = next_dp.mask_to_index_table[Int(new_mask)+1]
            end
            ins[I] = v
        end

        dp_data_list[level+1] = DP_Data(
            dim, order, level,
            subset_mask_list,
            mask_to_index_table,
            comps,
            ins,
        )
    end

    return dp_data_list
end





# # After you build the whole dp_data_list (k=0..n), call:
# function _attach_insertion_maps!(dp_list::Vector{DP_Data})
#     n = dp_list[end].order
#     @inbounds for k in 0:n-1
#         dp_data = dp_list[k+1]
#         dp_data_next = dp_list[k+2]
#         ins = Vector{Vector{Int}}(undef, length(dp_data.subset_mask_list))  # <-- Int, not Int32
#         for (I, mask) in enumerate(dp_data.subset_mask_list)
#             comp = dp_data.complement_subset_list[I]
#             v = Vector{Int}(undef, length(comp))
#             @inbounds for (pos, j) in enumerate(comp)
#                 new_mask = mask | _to_bits(j)
#                 v[pos] = dp_data_next.mask_to_index_table[Int(new_mask)+1]
#             end
#             ins[I] = v
#         end
#         dp_data.insertion_next_index_list = ins
#     end
# end



# """
# Build the Full List of DP_Data for ALL k=0,1,...,n
# ---
# Note: it should start from level zero to represent the initial state, when the DP function `A_0[[0]_2,[0]_3,...,[0]_m] ≡ A_0[∅,∅,...,∅] = 1`.
# - Named Args:
#     - `dim::Int`: the tensor dimension `m`
#     - `order::Int`: the tensor order (the size of the full set `[n]`)
# """
# function _build_DP_data_list(; dim::Int, order::Int)
#     dp_data_list = Vector{DP_Data}(undef, order + 1) # levels 0..n
#     @inbounds for level in 0:order
#         dp_data_list[level+1] = DP_Data(; dim=dim, order=order, level=level)
#     end
#     return dp_data_list
# end




mutable struct HyperDet{T,N}
    dim::Int
    order::Int # the tensor size for each dimension (assume cubic)

    anchor_dim::Int
    fusion_tensor::Array{T,N} # the cubic fusion tensor

    dp_data_list::Vector{DP_Data} # the full list of DP data for k=1..n
    hyperdet_value::T
end


"""
Constructor for Struct `HyperDet`
---
read metadata from the input fusion tenstor, and set the hyperdet value to zero.
"""
function HyperDet(fusion_tensor::Array{T,N}; anchor_dim::Int=1) where {T,N}
    @assert 1 <= anchor_dim <= N "`anchor_dim` must be between 1 and $N."

    dim = N
    order = size(fusion_tensor, 1)
    @assert all(size(fusion_tensor, d) == order for d in 1:N) "Currently only support cubic tensors."

    dp_data_list = _build_DP_data_list(dim=dim, order=order)

    hyperdet_value = zero(T)
    return HyperDet(dim, order, anchor_dim, fusion_tensor, dp_data_list, hyperdet_value)
end


# function HyperDet(fusion_tensor::Array{T,N}; anchor_dim::Int=1) where {T,N}
#     @assert 1 <= anchor_dim <= N "`anchor_dim` must be between 1 and $N."

#     dim = N
#     order = size(fusion_tensor, 1)
#     @assert all(size(fusion_tensor, d) == order for d in 1:N) "Currently only support cubic tensors."


#     # prepare DP data
#     dp_data_list = _build_DP_data_list(dim=dim, order=order)
#     _attach_insertion_maps!(dp_data_list) # attach insertion maps for all levels k=0..n-1

#     hyperdet_value = zero(T)

#     return HyperDet(dim, order, anchor_dim, fusion_tensor, dp_data_list, hyperdet_value)
# end


"bring anchor_dim to axis 1 as a zero-copy view"
@inline function _anchor_first(A::AbstractArray, anchor_dim::Int)
    if anchor_dim == 1
        return A
    else
        D = ndims(A)
        all = collect(1:D)
        rest = [d for d in all if d != anchor_dim]
        perm = (anchor_dim, rest...)
        return PermutedDimsArray(A, perm)
    end
end



@inline _parity_bit(pos::Int) = (pos - 1) & 1  # 0,1,0,1,...


"Zero out active region 1:n in each of M dims (for ping–pong buffers)."
@generated function _zero_active!(A::Array{T,M}, n::Int) where {T,M}
    idxs = Vector{Symbol}(undef, M)
    for d in 1:M
        idxs[d] = Symbol(:i_, d)
    end
    aref = Expr(:ref, :A, idxs...)
    inner = :($aref = zero(T))

    loop = inner
    for d in M:-1:1
        i = idxs[d]
        loop = quote
            @inbounds for $i in 1:n
                $loop
            end
        end
    end

    return quote
        $loop
        return nothing
    end
end


"Copy Tp[k1, :, :, ...] into preallocated Tp_k (M = N-1)."
function _copy_Tp_slice!(Tp_k::Array{T,M}, Tp::AbstractArray{T,N}, k1::Int) where {T,M,N}
    Tp_slice = Tp[k1, ntuple(_ -> Colon(), M)...]  # view is not recommended here due to heavy indexing later
    copy!(Tp_k, Tp_slice)
    return nothing
end


"One DP transition: A_next +=/=- Tp_k[...] * A[...] with fully unrolled loops in M dims."
@generated function _dp_step_unrolled!(
    A_next::Array{T,M},
    A::Array{T,M},
    dp_data::DP_Data,
    Tp_k::Array{T,M},
) where {T,M}

    # Indices correspond to subset labels for dims 2..N, i.e. I_2..I_{M+1}
    Is = Vector{Symbol}(undef, M)
    compsyms = Vector{Symbol}(undef, M)
    inssyms = Vector{Symbol}(undef, M)
    possyms = Vector{Symbol}(undef, M)
    jsyms = Vector{Symbol}(undef, M)
    newsyms = Vector{Symbol}(undef, M)

    @inbounds for d in 1:M
        Is[d] = Symbol(:I_, d + 1)
        compsyms[d] = Symbol(:comp_, d + 1)
        inssyms[d] = Symbol(:ins_, d + 1)
        possyms[d] = Symbol(:pos_, d + 1)
        jsyms[d] = Symbol(:j_, d + 1)
        newsyms[d] = Symbol(:newI_, d + 1)
    end

    Aref = Expr(:ref, :A, Is...)
    A_nextref = Expr(:ref, :A_next, newsyms...)
    Tpref = Expr(:ref, :Tp_k, jsyms...)

    get_prev = :(prev = @inbounds $Aref)
    cond_continue = :(iszero(prev) && continue)

    # parity = xor(_parity_bit(pos_2), ..., _parity_bit(pos_{M+1}))
    pexpr = :(_parity_bit($(possyms[1])))
    @inbounds for d in 2:M
        pexpr = :($pexpr ⊻ _parity_bit($(possyms[d])))
    end
    parity_stmt = :(parity = $pexpr)

    val_stmt = :(val = @inbounds $Tpref * prev)

    update_block = quote
        $parity_stmt
        $val_stmt
        if parity == 0
            @inbounds $A_nextref += val
        else
            @inbounds $A_nextref -= val
        end
    end

    # Build complement-position loops: pos_{M+1} outer ... pos_2 inner (pos_2 innermost)
    inner = update_block
    @inbounds for d in M:-1:1
        pos = possyms[d]
        comp = compsyms[d]
        ins = inssyms[d]
        j = jsyms[d]
        newI = newsyms[d]
        inner = quote
            @inbounds for $pos in 1:length($comp)
                $j = $comp[$pos]
                $newI = $ins[$pos]
                $inner
            end
        end
    end

    core = quote
        $get_prev
        $cond_continue
        $inner
    end

    # Build subset-index loops: I_{M+1} outer ... I_2 inner (I_2 innermost)
    body = core
    @inbounds for d in M:-1:1
        I = Is[d]
        comp = compsyms[d]
        ins = inssyms[d]
        body = quote
            @inbounds for $I in 1:nk
                $comp = comps[$I]
                $ins = inslist[$I]
                $body
            end
        end
    end

    return quote
        comps = dp_data.complement_subset_list
        inslist = dp_data.insertion_next_index_list
        nk = length(dp_data.subset_mask_list)
        $body
        return nothing
    end
end


# Generic DP for all N ≥ 3 using anchored dimension, with ping–pong buffers and Tp-slice buffer.
function _compute_hyperdet_generic(hd::HyperDet{T,N}, Tp) where {T,N}
    @assert N ≥ 3
    M = N - 1
    n = hd.order

    # max_len = max_k binomial(n,k)
    max_len = 0
    @inbounds for dp in hd.dp_data_list
        l = length(dp.subset_mask_list)
        if l > max_len
            max_len = l
        end
    end

    # ping–pong buffers sized by max_len
    A = zeros(T, ntuple(_ -> max_len, M))
    A_next = zeros(T, ntuple(_ -> max_len, M))
    @inbounds A[1] = one(T)   # equivalent to A[1,1,...,1] = 1

    # contiguous slice buffer Tp_k[j2, j3, ..., j_{M+1}] for each k1
    Tp_k = Array{T}(undef, ntuple(_ -> n, M))

    @inbounds for k in 0:n-1
        dp_data = hd.dp_data_list[k+1]   # level k
        dp_data_next = hd.dp_data_list[k+2]   # level k+1

        n_next = length(dp_data_next.subset_mask_list)

        # Clear only active region in A_next
        _zero_active!(A_next, n_next)

        # Prepare dense contiguous Tp_k = Tp[k+1, :, :, ...]
        _copy_Tp_slice!(Tp_k, Tp, k + 1)

        # DP step (fully unrolled in M)
        _dp_step_unrolled!(A_next, A, dp_data, Tp_k)

        # swap buffers
        A, A_next = A_next, A
    end

    return @inbounds first(A)
end





"""
Recurrence implemented verbatim:
A_{k+1}[[k]_2 ∪ {j_2},...,[k]_m ∪ {j_m}] += (∏_α (-1)^(r_α-1)) * T[k+1,j_2,...,j_m] * A_k[S_2,...,S_m],
where `r_α` is the 1-based position of `j_α` in the ascending-sorted complement subset `j_α ∈ [n]/[k]_α`.
"""
function compute_hyperdet(hd::HyperDet{T,N})::T where {T,N}
    @assert hd.dim == N
    n = hd.order
    Tp = _anchor_first(hd.fusion_tensor, hd.anchor_dim)

    hyperdet_value = MLStyle.@match N begin
        1 => Tp[1] # 1D case, just return the only entry
        2 => det(Tp) # 2D case, just return the determinant
        3 => begin # 3D case
            M = N - 1 # the number of free dimensions after anchoring one dimension

            max_len = 0 # maximal number of subset labels over all levels
            for dp in hd.dp_data_list
                l = length(dp.subset_mask_list)
                if l > max_len
                    max_len = l
                end
            end

            # ping–pong buffers
            A = zeros(T, ntuple(_ -> max_len, M))
            A_next = zeros(T, ntuple(_ -> max_len, M))
            @inbounds A[1] = one(T) # initial condition at level k = 0

            Tp_first_dim_anchored = Array{T}(undef, ntuple(_ -> n, M)) # preallocate the slice buffer for `Tp[k+1, :, :, :]` by fixing the first dim. Note: We will heavily indexing this sub-array, so `@view` is not recommended here 

            @inbounds for k in 0:n-1
                dp_data = hd.dp_data_list[k+1] # level k
                dp_data_next = hd.dp_data_list[k+2] # level k+1 

                complement_subset_list = dp_data.complement_subset_list
                insertion_next_index_list = dp_data.insertion_next_index_list
                dp_data_subset_mask_list = dp_data.subset_mask_list

                fill!(A_next, zero(T))
                copyto!(Tp_first_dim_anchored, Tp[k+1, (Colon() for _ in 1:M)...]) # heavy indexing, so `@view` is not recommended!

                # for better cache performance of reading `A[I_2, I_3]`, we need to loop over I_3 first, then I_2. Note: `enumerate()` is slightly faster than `eachindex()`
                for (I_3, _) in enumerate(dp_data_subset_mask_list)
                    comp_3 = complement_subset_list[I_3]
                    ins_idx_3 = insertion_next_index_list[I_3]
                    for (I_2, _) in enumerate(dp_data_subset_mask_list)
                        comp_2 = complement_subset_list[I_2]
                        ins_idx_2 = insertion_next_index_list[I_2]

                        prev = A[I_2, I_3]
                        prev == 0 && continue # skip zero entries                            

                        for (pos_3, j_3) in enumerate(comp_3)
                            new_subset_idx_3 = ins_idx_3[pos_3]
                            for (pos_2, j_2) in enumerate(comp_2)
                                new_subset_idx_2 = ins_idx_2[pos_2] # use precomputed insertion map
                                parity = (pos_2 + pos_3 - M) & 1 # bitwise AND is slightly faster than modulo 2

                                val = Tp_first_dim_anchored[j_2, j_3] * prev
                                if parity == 0
                                    A_next[new_subset_idx_2, new_subset_idx_3] += val
                                else
                                    A_next[new_subset_idx_2, new_subset_idx_3] -= val
                                end
                            end
                        end
                    end
                end
                (A, A_next) = (A_next, A) # swap ping-pong buffers
            end
            first(A) # only one entry left at the end
        end
        4 => begin # 4D case
            M = N - 1 # the number of free dimensions after anchoring one dimension

            max_len = 0 # maximal number of subset labels over all levels
            for dp in hd.dp_data_list
                l = length(dp.subset_mask_list)
                if l > max_len
                    max_len = l
                end
            end

            # ping–pong buffers
            A = zeros(T, ntuple(_ -> max_len, M))
            A_next = zeros(T, ntuple(_ -> max_len, M))
            @inbounds A[1] = one(T) # initial condition at level k = 0

            Tp_first_dim_anchored = Array{T}(undef, ntuple(_ -> n, M)) # preallocate the slice buffer for `Tp[k+1, :, :, :]` by fixing the first dim. Note: We will heavily indexing this sub-array, so `@view` is not recommended here 

            @inbounds for k in 0:n-1
                dp_data = hd.dp_data_list[k+1] # level k
                dp_data_next = hd.dp_data_list[k+2] # level k+1 

                complement_subset_list = dp_data.complement_subset_list
                insertion_next_index_list = dp_data.insertion_next_index_list
                dp_data_subset_mask_list = dp_data.subset_mask_list

                fill!(A_next, zero(T))
                copyto!(Tp_first_dim_anchored, Tp[k+1, (Colon() for _ in 1:M)...]) # heavy indexing, so `@view` is not recommended!

                # for better cache performance of reading `A[I_2, I_3, I_4]`, we need to loop over I_4 first, then I_3, I_2. Note: `enumerate()` is slightly faster than `eachindex()`
                for (I_4, _) in enumerate(dp_data_subset_mask_list)
                    comp_4 = complement_subset_list[I_4]
                    ins_idx_4 = insertion_next_index_list[I_4]
                    for (I_3, _) in enumerate(dp_data_subset_mask_list)
                        comp_3 = complement_subset_list[I_3]
                        ins_idx_3 = insertion_next_index_list[I_3]
                        for (I_2, _) in enumerate(dp_data_subset_mask_list)
                            comp_2 = complement_subset_list[I_2]
                            ins_idx_2 = insertion_next_index_list[I_2]

                            prev = A[I_2, I_3, I_4]
                            prev == 0 && continue # skip zero entries                            

                            for (pos_4, j_4) in enumerate(comp_4)
                                new_subset_idx_4 = ins_idx_4[pos_4]
                                for (pos_3, j_3) in enumerate(comp_3)
                                    new_subset_idx_3 = ins_idx_3[pos_3]
                                    for (pos_2, j_2) in enumerate(comp_2)
                                        new_subset_idx_2 = ins_idx_2[pos_2] # use precomputed insertion map
                                        parity = (pos_2 + pos_3 + pos_4 - M) & 1 # bitwise AND is slightly faster than modulo 2

                                        val = Tp_first_dim_anchored[j_2, j_3, j_4] * prev
                                        if parity == 0
                                            A_next[new_subset_idx_2, new_subset_idx_3, new_subset_idx_4] += val
                                        else
                                            A_next[new_subset_idx_2, new_subset_idx_3, new_subset_idx_4] -= val
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
                (A, A_next) = (A_next, A) # swap ping-pong buffers
            end
            first(A) # only one entry left at the end
        end
        5 => begin # 5D case
            M = N - 1 # the number of free dimensions after anchoring one dimension

            max_len = 0 # maximal number of subset labels over all levels
            for dp in hd.dp_data_list
                l = length(dp.subset_mask_list)
                if l > max_len
                    max_len = l
                end
            end

            # ping–pong buffers
            A = zeros(T, ntuple(_ -> max_len, M))
            A_next = zeros(T, ntuple(_ -> max_len, M))
            @inbounds A[1] = one(T) # initial condition at level k = 0

            Tp_first_dim_anchored = Array{T}(undef, ntuple(_ -> n, M)) # preallocate the slice buffer for `Tp[k+1, :, :, :]` by fixing the first dim. Note: We will heavily indexing this sub-array, so `@view` is not recommended here 

            @inbounds for k in 0:n-1
                dp_data = hd.dp_data_list[k+1] # level k
                dp_data_next = hd.dp_data_list[k+2] # level k+1 

                complement_subset_list = dp_data.complement_subset_list
                insertion_next_index_list = dp_data.insertion_next_index_list
                dp_data_subset_mask_list = dp_data.subset_mask_list

                fill!(A_next, zero(T))
                copyto!(Tp_first_dim_anchored, Tp[k+1, (Colon() for _ in 1:M)...]) # heavy indexing, so `@view` is not recommended!

                # for better cache performance of reading `A[I_2, I_3, I_4, I_5]`, we need to loop over I_5 first, then I_4, I_3, I_2. Note: `enumerate()` is slightly faster than `eachindex()`
                for (I_5, _) in enumerate(dp_data_subset_mask_list)
                    comp_5 = complement_subset_list[I_5]
                    ins_idx_5 = insertion_next_index_list[I_5]
                    for (I_4, _) in enumerate(dp_data_subset_mask_list)
                        comp_4 = complement_subset_list[I_4]
                        ins_idx_4 = insertion_next_index_list[I_4]
                        for (I_3, _) in enumerate(dp_data_subset_mask_list)
                            comp_3 = complement_subset_list[I_3]
                            ins_idx_3 = insertion_next_index_list[I_3]
                            for (I_2, _) in enumerate(dp_data_subset_mask_list)
                                comp_2 = complement_subset_list[I_2]
                                ins_idx_2 = insertion_next_index_list[I_2]

                                prev = A[I_2, I_3, I_4, I_5]
                                prev == 0 && continue # skip zero entries                            

                                for (pos_5, j_5) in enumerate(comp_5)
                                    new_subset_idx_5 = ins_idx_5[pos_5]
                                    for (pos_4, j_4) in enumerate(comp_4)
                                        new_subset_idx_4 = ins_idx_4[pos_4]
                                        for (pos_3, j_3) in enumerate(comp_3)
                                            new_subset_idx_3 = ins_idx_3[pos_3]
                                            for (pos_2, j_2) in enumerate(comp_2)
                                                new_subset_idx_2 = ins_idx_2[pos_2] # use precomputed insertion map
                                                parity = (pos_2 + pos_3 + pos_4 + pos_5 - M) & 1 # bitwise AND is slightly faster than modulo 2

                                                val = Tp_first_dim_anchored[j_2, j_3, j_4, j_5] * prev
                                                if parity == 0
                                                    A_next[new_subset_idx_2, new_subset_idx_3, new_subset_idx_4, new_subset_idx_5] += val
                                                else
                                                    A_next[new_subset_idx_2, new_subset_idx_3, new_subset_idx_4, new_subset_idx_5] -= val
                                                end
                                            end
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
                (A, A_next) = (A_next, A) # swap ping-pong buffers
            end
            first(A) # only one entry left at the end
        end
        _ => begin # generic case (generated function design following the hand-written 3D/4D cases above)
            _compute_hyperdet_generic(hd, Tp)
        end
    end

    hd.hyperdet_value = hyperdet_value
    return hyperdet_value
end

"add a method to directly compute hyperdet from the fusion tensor"
function compute_hyperdet(fusion_tensor::Array{T,N}) where {T,N}
    return compute_hyperdet(HyperDet(fusion_tensor))
end


# test
function run_test()
    m = 4
    n = 9
    T = randn(ComplexF64, ntuple(_ -> n, m)) # test tensor
    @show @btime compute_hyperdet(HyperDet($T))

    begin # check
        m = 4
        n = 2
        @show T = reshape(0:0.1:1.5, ntuple(_ -> n, m)) |> collect # test tensor
        @show res = compute_hyperdet(HyperDet(T))
        @assert res ≈ 2.7755575615628914E-17
    end
end

end # end module
