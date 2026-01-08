module Anchored_HyperDeterminant

using LinearAlgebra, MLStyle
using BenchmarkTools

export HyperDet, DP_Data, compute_hyperdet

"""
Data Structure to Hold DP Metadata for One Level k
---
- Fields:
    - `dim::Int`: tensor ndims
    - `order::Int`: tensor size for each dimension (assume cubic)
    - `level::Int`: current level k
    - `subset_mask_list::Vector{UInt}`: the list of k-subset bitmasks
    - `mask_to_index_table::Vector{Int}`: the dense vector table `mask -> index of subset_mask_list`. Here we choose to use vector rather than dictionary because indexing is always faster than dictionary lookup (due to hashing overhead), in particular for deep hot loops when evaluating hyperdeterminants!
    - `complement_subset_list::Vector{Vector{Int}}`: pre-compute the complement subsets for each k-subset
    - `insertion_next_index_list::Vector{Vector{Int}}`: pre-compute the insertion indices for level `k -> k+1`
"""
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

const _DP_CACHE = Dict{Tuple{Int,Int},Vector{DP_Data}}()
const _DP_CACHE_LOCK = ReentrantLock() # to ensure thread-safety

@inline function _dp_cached(dim::Int, order::Int)::Vector{DP_Data}
    key = (dim, order)
    cached = get(_DP_CACHE, key, nothing)
    if cached !== nothing
        return cached
    end
    lock(_DP_CACHE_LOCK) do
        cached2 = get(_DP_CACHE, key, nothing)
        if cached2 === nothing
            _DP_CACHE[key] = _build_DP_data_list(dim=dim, order=order)
        end
    end
    return _DP_CACHE[key]
end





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



# function _build_mask_to_index_map(; subset_mask_list::Vector{UInt})::Dict{UInt,Int}
#     mask_to_index_map = Dict{UInt,Int}()
#     for (i, mask) in enumerate(subset_mask_list)
#         mask_to_index_map[mask] = i
#     end
#     return mask_to_index_map
# end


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




struct HyperDet{T,N}
    dim::Int
    order::Int # the tensor size for each dimension (assume cubic)

    anchor_dim::Int
    fusion_tensor::Array{T,N} # the cubic fusion tensor

    dp_data_list::Vector{DP_Data} # the full list of DP data for k=1..n
    # hyperdet_value::T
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

    # dp_data_list = _build_DP_data_list(dim=dim, order=order)
    dp_data_list = _dp_cached(dim, order)

    # hyperdet_value = zero(T)
    return HyperDet(dim, order, anchor_dim, fusion_tensor, dp_data_list)
end


"bring anchor_dim to axis 1 as a zero-copy view"
@inline function _anchor_first(A::AbstractArray, anchor_dim::Int)
    if anchor_dim == 1
        return A
    else
        D = ndims(A)
        all = collect(1:D)
        rest = [d for d in all if d != anchor_dim]
        perm = (anchor_dim, rest...)

        return PermutedDimsArray(A, perm) # zero-copy view
    end
end



@inline _parity_bit(pos::Int) = (pos - 1) & 1  # 0,1,0,1,...




"""
Generated Function to Compute HyperDet for Any Dimension N ≥ 3 with Anchored Dimension
---
The generated function implements exactly the same logic (basically unrolled the code) as the hand-written 3D/4D/5D cases in `compute_hyperdet()` but can handle any dimension `N ≥ 3` dynamically. This implementation only suffers a tiny performance overhead (about 1.5 times slower) probably due to the problematic inline code generation.
"""
@generated function _compute_hyperdet_generic(hd::HyperDet{T,N}, Tp::AbstractArray{T,N}) where {T,N}
    M = N - 1
    @assert N ≥ 3

    # ----- symbols for each free dimension d = 2..N -----
    I = Dict(d => Symbol(:I_, d) for d in 2:N)
    comp = Dict(d => Symbol(:comp_, d) for d in 2:N)
    ins = Dict(d => Symbol(:ins_, d) for d in 2:N)
    pos = Dict(d => Symbol(:pos_, d) for d in 2:N)
    j = Dict(d => Symbol(:j_, d) for d in 2:N)
    new_I = Dict(d => Symbol(:new_I_, d) for d in 2:N)
    parity = Dict(d => Symbol(:parity_, d) for d in 2:N)

    # bases carried down the recursion (use your naming style)
    base_prev = Dict(d => Symbol(:base_prev_, d) for d in 3:N)
    base_next = Dict(d => Symbol(:base_next_, d) for d in 3:N)
    base_T = Dict(d => Symbol(:base_T_, d) for d in 3:N)
    parity_acc = Dict(d => Symbol(:parity_acc_, d) for d in 3:N)

    # powers: L_pow_p = max_len^p, n_pow_p = n^p for p = 1..(M-1) = (N-2)
    L_pow = Dict(p => Symbol(:L_pow_, p) for p in 1:max(1, M - 1))
    n_pow = Dict(p => Symbol(:n_pow_, p) for p in 1:max(1, M - 1))

    # Tp slice: Tp[k, :, :, ...] with M colons
    tp_slice_ref = Expr(:ref, :Tp, :k, (:(Colon()) for _ in 1:M)...)

    # ----- recursive construction of nested loops -----
    function build_loops(d::Int, base_prev_expr, base_next_expr, base_T_expr, parity_acc_expr)
        if d == 2
            I_2 = I[2]
            comp_2 = comp[2]
            ins_2 = ins[2]
            pos_2 = pos[2]
            j_2 = j[2]
            new_I_2 = new_I[2]
            parity_2 = parity[2]

            return quote
                for ($I_2, _) in enumerate(dp_data_subset_mask_list)
                    $comp_2 = complement_subset_list[$I_2]
                    $ins_2 = insertion_next_index_list[$I_2]

                    prev = A[$I_2+$base_prev_expr]

                    for ($pos_2, $j_2) in enumerate($comp_2)
                        $new_I_2 = $ins_2[$pos_2]
                        $parity_2 = ($pos_2 - 1) & 1

                        parity_total = @fastmath $parity_2 ⊻ $parity_acc_expr
                        idxT = $j_2 + $base_T_expr
                        idxA_n = $new_I_2 + $base_next_expr

                        val = @fastmath Tp_first_dim_anchored[idxT] * prev
                        if iszero(parity_total)
                            @fastmath A_next[idxA_n] += val
                        else
                            @fastmath A_next[idxA_n] -= val
                        end
                    end
                end
            end
        else
            I_d = I[d]
            comp_d = comp[d]
            ins_d = ins[d]
            pos_d = pos[d]
            j_d = j[d]
            new_I_d = new_I[d]
            parity_d = parity[d]

            # coefficient exponent p = d-2 ∈ 1..(N-2)
            p = d - 2
            Lc = L_pow[p]
            nc = n_pow[p]

            bp = base_prev[d]
            bn = base_next[d]
            bt = base_T[d]
            pa = parity_acc[d]

            inner = build_loops(d - 1, bp, bn, bt, pa)

            return quote
                for ($I_d, _) in enumerate(dp_data_subset_mask_list)
                    $comp_d = complement_subset_list[$I_d]
                    $ins_d = insertion_next_index_list[$I_d]

                    $bp = $base_prev_expr + ($I_d - 1) * $Lc

                    for ($pos_d, $j_d) in enumerate($comp_d)
                        $new_I_d = $ins_d[$pos_d]
                        $parity_d = ($pos_d - 1) & 1

                        $bn = $base_next_expr + ($new_I_d - 1) * $Lc
                        $bt = $base_T_expr + ($j_d - 1) * $nc
                        $pa = @fastmath $parity_acc_expr ⊻ $parity_d

                        $inner
                    end
                end
            end
        end
    end

    loops = build_loops(N, 0, 0, 0, 0)

    # ----- power precompute statements -----
    pow_stmts = Expr[]
    if M - 1 ≥ 1
        push!(pow_stmts, :($(L_pow[1]) = max_len))
        push!(pow_stmts, :($(n_pow[1]) = n))
        for p in 2:(M-1)
            push!(pow_stmts, :($(L_pow[p]) = $(L_pow[p-1]) * max_len))
            push!(pow_stmts, :($(n_pow[p]) = $(n_pow[p-1]) * n))
        end
    end

    # optional explicit init of carried variables (keeps the “hand-written style” feel)
    decls = Expr[]
    for d in 3:N
        push!(decls, :($(base_prev[d]) = 0))
        push!(decls, :($(base_next[d]) = 0))
        push!(decls, :($(base_T[d]) = 0))
        push!(decls, :($(parity_acc[d]) = 0))
    end

    return quote
        n = hd.order

        max_len = 0
        for dp in hd.dp_data_list
            l = length(dp.subset_mask_list)
            if l > max_len
                max_len = l
            end
        end

        $(pow_stmts...)

        A = zeros(T, max_len^$M)
        A_next = zeros(T, max_len^$M)
        @inbounds A[1] = one(T)

        Tp_first_dim_anchored = zeros(T, n^$M)

        @inbounds for k in 1:n
            dp_data = hd.dp_data_list[k]
            dp_data_next = hd.dp_data_list[k+1]  # kept for consistency (unused here, as in your style)

            complement_subset_list = dp_data.complement_subset_list
            insertion_next_index_list = dp_data.insertion_next_index_list
            dp_data_subset_mask_list = dp_data.subset_mask_list

            fill!(A_next, zero(T))
            copyto!(Tp_first_dim_anchored, $tp_slice_ref)

            $(decls...)
            $loops

            (A, A_next) = (A_next, A)
        end

        first(A)
    end
end



"""
DP Alogirithm to Compute Hyperdeterminant with Anchored Dimension
---
The algorithm anchors one dimension (specified by `anchor_dim`), and computes the hyperdeterminant via dynamic programming on the remaining `N-1` dimensions. The recurrence relation is given by:
```
A_{k+1}[[k]_2 ∪ {j_2},...,[k]_m ∪ {j_m}] += (∏_α (-1)^(r_α-1)) * T[k+1,j_2,...,j_m] * A_k[S_2,...,S_m],
```
where `A_k` is the DP table at level-k, `T` is the anchored fusion tensor, `[k]_α` is the α-th k-subset at level-k, and `S_α = [k]_α` is the α-th subset at level-k. The product runs over all free dimensions `α = 2,...,N`, and `j_α ∈ [n]/[k]_α` are the elements in the complement subset. The sign factor is determined by the parity of the sum of positions `r_α` of `j_α` in the complement subsets.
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

            # ping–pong buffers. We flatten `A` and `A_next` to speed up indexing in the very deep loops below
            A = zeros(T, max_len^M)
            A_next = zeros(T, max_len^M)
            @inbounds A[1] = one(T) # initial condition at level k = 0

            Tp_first_dim_anchored = zeros(T, n^M) # preallocate the flattened slice buffer. The linear index has j2 running the fastest: idx = j2 + n*(j3-1) + n^2*(j4-1) + ...

            @inbounds for k in 1:n
                dp_data = hd.dp_data_list[k] # level k
                dp_data_next = hd.dp_data_list[k+1] # level k+1 

                complement_subset_list = dp_data.complement_subset_list
                insertion_next_index_list = dp_data.insertion_next_index_list
                dp_data_subset_mask_list = dp_data.subset_mask_list

                fill!(A_next, zero(T))
                copyto!(Tp_first_dim_anchored, Tp[k, (Colon() for _ in 1:M)...]) # `@view` slow down here since we have doing heavy indexing here. Note: `copyto!()` automatically flattens the data into 1D, so `vec()` with extra allocation is not needed

                for (I_3, _) in enumerate(dp_data_subset_mask_list)
                    comp_3 = complement_subset_list[I_3]
                    ins_3 = insertion_next_index_list[I_3]
                    for (pos_3, j_3) in enumerate(comp_3)
                        new_I_3 = ins_3[pos_3]
                        parity_3 = (pos_3 - 1) & 1

                        for (I_2, _) in enumerate(dp_data_subset_mask_list)
                            comp_2 = complement_subset_list[I_2]
                            ins_2 = insertion_next_index_list[I_2]

                            prev = A[I_2+(I_3-1)*max_len] # linear index with I_2 running the fastest
                            for (pos_2, j_2) in enumerate(comp_2)
                                new_I_2 = ins_2[pos_2]
                                parity_2 = (pos_2 - 1) & 1

                                # `@fastmath` macro is used for further speedup (about 14%)
                                parity = @fastmath parity_2 ⊻ parity_3
                                val = @fastmath Tp_first_dim_anchored[j_2+(j_3-1)*n] * prev
                                if iszero(parity)
                                    @fastmath A_next[new_I_2+(new_I_3-1)*max_len] += val
                                else
                                    @fastmath A_next[new_I_2+(new_I_3-1)*max_len] -= val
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

            # ping–pong buffers. We flatten `A` and `A_next` to speed up indexing in the very deep loops below
            A = zeros(T, max_len^M)
            A_next = zeros(T, max_len^M)
            @inbounds A[1] = one(T) # initial condition at level k = 0

            Tp_first_dim_anchored = zeros(T, n^M) # preallocate the flattened slice buffer. The linear index has j2 running the fastest: idx = j2 + n*(j3-1) + n^2*(j4-1) + ...

            @inbounds for k in 1:n
                dp_data = hd.dp_data_list[k] # level k
                dp_data_next = hd.dp_data_list[k+1] # level k+1 

                complement_subset_list = dp_data.complement_subset_list
                insertion_next_index_list = dp_data.insertion_next_index_list
                dp_data_subset_mask_list = dp_data.subset_mask_list

                fill!(A_next, zero(T))
                copyto!(Tp_first_dim_anchored, Tp[k, (Colon() for _ in 1:M)...]) # `@view` slow down here since we have doing heavy indexing here. Note: `copyto!()` automatically flattens the data into 1D, so `vec()` with extra allocation is not needed

                for (I_4, _) in enumerate(dp_data_subset_mask_list)
                    comp_4 = complement_subset_list[I_4]
                    ins_4 = insertion_next_index_list[I_4]
                    for (pos_4, j_4) in enumerate(comp_4)
                        new_I_4 = ins_4[pos_4]
                        parity_4 = (pos_4 - 1) & 1

                        for (I_3, _) in enumerate(dp_data_subset_mask_list)
                            comp_3 = complement_subset_list[I_3]
                            ins_3 = insertion_next_index_list[I_3]
                            for (pos_3, j_3) in enumerate(comp_3)
                                new_I_3 = ins_3[pos_3]
                                parity_3 = (pos_3 - 1) & 1

                                for (I_2, _) in enumerate(dp_data_subset_mask_list)
                                    comp_2 = complement_subset_list[I_2]
                                    ins_2 = insertion_next_index_list[I_2]

                                    prev = @fastmath A[I_2+(I_3-1)*max_len+(I_4-1)*max_len*max_len] # linear index with I_2 running the fastest
                                    for (pos_2, j_2) in enumerate(comp_2)
                                        new_I_2 = ins_2[pos_2]
                                        parity_2 = (pos_2 - 1) & 1

                                        # `@fastmath` macro is used for further speedup (about 14%)
                                        parity = @fastmath parity_2 ⊻ parity_3 ⊻ parity_4
                                        val = @fastmath Tp_first_dim_anchored[j_2+(j_3-1)*n+(j_4-1)*n*n] * prev

                                        new_dp_idx = @fastmath new_I_2 + (new_I_3 - 1) * max_len + (new_I_4 - 1) * max_len * max_len
                                        if iszero(parity)
                                            A_next[new_dp_idx] += val
                                        else
                                            A_next[new_dp_idx] -= val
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


            # # ping–pong buffers
            # A = zeros(T, ntuple(_ -> max_len, M))
            # A_next = zeros(T, ntuple(_ -> max_len, M))
            # @inbounds A[1] = one(T) # initial condition at level k = 0

            # Tp_first_dim_anchored = Array{T}(undef, ntuple(_ -> n, M)) # preallocate the slice buffer for `Tp[k+1, :, :, :]` by fixing the first dim
            # @inbounds for k in 0:n-1
            #     dp_data = hd.dp_data_list[k+1] # level k
            #     dp_data_next = hd.dp_data_list[k+2] # level k+1 

            #     complement_subset_list = dp_data.complement_subset_list
            #     insertion_next_index_list = dp_data.insertion_next_index_list
            #     dp_data_subset_mask_list = dp_data.subset_mask_list

            #     fill!(A_next, zero(T))
            #     copyto!(Tp_first_dim_anchored, Tp[k+1, (Colon() for _ in 1:M)...]) # heavy indexing, so `@view` will be 1.5 times slower here

            #     # for better cache performance, we need to loop innermost index first. Note: `enumerate()` is somehow slightly faster than `eachindex()`
            #     for (I_4, _) in enumerate(dp_data_subset_mask_list)
            #         comp_4 = complement_subset_list[I_4]
            #         ins_idx_4 = insertion_next_index_list[I_4]
            #         for (I_3, _) in enumerate(dp_data_subset_mask_list)
            #             comp_3 = complement_subset_list[I_3]
            #             ins_idx_3 = insertion_next_index_list[I_3]
            #             for (I_2, _) in enumerate(dp_data_subset_mask_list)
            #                 comp_2 = complement_subset_list[I_2]
            #                 ins_idx_2 = insertion_next_index_list[I_2]

            #                 prev = A[I_2, I_3, I_4]
            #                 for (pos_4, j_4) in enumerate(comp_4)
            #                     new_subset_idx_4 = ins_idx_4[pos_4]
            #                     for (pos_3, j_3) in enumerate(comp_3)
            #                         new_subset_idx_3 = ins_idx_3[pos_3]
            #                         for (pos_2, j_2) in enumerate(comp_2)
            #                             new_subset_idx_2 = ins_idx_2[pos_2]

            #                             parity = (pos_2 + pos_3 + pos_4 - M) & 1 # bitwise AND is slightly faster than modulo 2
            #                             val = Tp_first_dim_anchored[j_2, j_3, j_4] * prev
            #                             if iszero(parity)
            #                                 A_next[new_subset_idx_2, new_subset_idx_3, new_subset_idx_4] += val
            #                             else
            #                                 A_next[new_subset_idx_2, new_subset_idx_3, new_subset_idx_4] -= val
            #                             end
            #                         end
            #                     end
            #                 end
            #             end
            #         end
            #     end
            #     (A, A_next) = (A_next, A) # swap ping-pong buffers
            # end
            # first(A) # only one entry left at the end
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

            # ping–pong buffers. We flatten `A` and `A_next` to speed up indexing in the very deep loops below
            A = zeros(T, max_len^M)
            A_next = zeros(T, max_len^M)
            @inbounds A[1] = one(T) # initial condition at level k = 0

            Tp_first_dim_anchored = zeros(T, n^M) # preallocate the flattened slice buffer. The linear index has j2 running the fastest: idx = j2 + n*(j3-1) + n^2*(j4-1) + ...

            @inbounds for k in 1:n
                dp_data = hd.dp_data_list[k] # level k
                dp_data_next = hd.dp_data_list[k+1] # level k+1 

                complement_subset_list = dp_data.complement_subset_list
                insertion_next_index_list = dp_data.insertion_next_index_list
                dp_data_subset_mask_list = dp_data.subset_mask_list

                fill!(A_next, zero(T))
                copyto!(Tp_first_dim_anchored, Tp[k, (Colon() for _ in 1:M)...]) # `@view` slow down here since we have doing heavy indexing here. Note: `copyto!()` automatically flattens the data into 1D, so `vec()` with extra allocation is not needed

                for (I_5, _) in enumerate(dp_data_subset_mask_list)
                    comp_5 = complement_subset_list[I_5]
                    ins_5 = insertion_next_index_list[I_5]
                    for (pos_5, j_5) in enumerate(comp_5)
                        new_I_5 = ins_5[pos_5]
                        parity_5 = (pos_5 - 1) & 1
                        for (I_4, _) in enumerate(dp_data_subset_mask_list)
                            comp_4 = complement_subset_list[I_4]
                            ins_4 = insertion_next_index_list[I_4]
                            for (pos_4, j_4) in enumerate(comp_4)
                                new_I_4 = ins_4[pos_4]
                                parity_4 = (pos_4 - 1) & 1

                                for (I_3, _) in enumerate(dp_data_subset_mask_list)
                                    comp_3 = complement_subset_list[I_3]
                                    ins_3 = insertion_next_index_list[I_3]
                                    for (pos_3, j_3) in enumerate(comp_3)
                                        new_I_3 = ins_3[pos_3]
                                        parity_3 = (pos_3 - 1) & 1

                                        for (I_2, _) in enumerate(dp_data_subset_mask_list)
                                            comp_2 = complement_subset_list[I_2]
                                            ins_2 = insertion_next_index_list[I_2]

                                            prev = A[I_2+(I_3-1)*max_len+(I_4-1)*max_len*max_len+(I_5-1)*max_len*max_len*max_len] # linear index with I_2 running the fastest
                                            for (pos_2, j_2) in enumerate(comp_2)
                                                new_I_2 = ins_2[pos_2]
                                                parity_2 = (pos_2 - 1) & 1

                                                # `@fastmath` macro is used for further speedup (about 14%)
                                                parity = @fastmath parity_2 ⊻ parity_3 ⊻ parity_4 ⊻ parity_5
                                                val = @fastmath Tp_first_dim_anchored[j_2+(j_3-1)*n+(j_4-1)*n*n+(j_5-1)*n*n*n] * prev
                                                if iszero(parity)
                                                    @fastmath A_next[new_I_2+(new_I_3-1)*max_len+(new_I_4-1)*max_len*max_len+(new_I_5-1)*max_len*max_len*max_len] += val
                                                else
                                                    @fastmath A_next[new_I_2+(new_I_3-1)*max_len+(new_I_4-1)*max_len*max_len+(new_I_5-1)*max_len*max_len*max_len] -= val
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
        _ => begin # generic case (generated function design following the hand-written 3D/4D/5D cases above), with almost zero performance downgrading!
            _compute_hyperdet_generic(hd, Tp)
        end
    end

    # hd.hyperdet_value = hyperdet_value
    return hyperdet_value
end

"add a method to directly compute hyperdet from the fusion tensor"
function compute_hyperdet(fusion_tensor::Array{T,N}) where {T,N}
    return compute_hyperdet(HyperDet(fusion_tensor))
end


# test
function run_test(; run_bench::Bool=true)
    begin # check
        m = 4
        n = 2
        @show T = reshape(0:0.1:1.5, ntuple(_ -> n, m)) |> collect # test tensor
        @show res = compute_hyperdet(HyperDet(T))
        @assert res ≈ 2.7755575615628914E-17
    end

    begin # check
        m = 3
        n = 2
        @show T = reshape(0:0.1:0.7, ntuple(_ -> n, m)) |> collect # test tensor
        @show res = compute_hyperdet(HyperDet(T))
        @assert res ≈ -0.16
    end

    if run_bench
        m = 4
        n = 9
        T = reshape([sin(x + im * sin(x)) for x in 0:(n^m-1)], ntuple(_ -> n, m)) # test tensor

        hd = HyperDet(T)
        @show @btime compute_hyperdet($hd)
    end

end

end # end module
