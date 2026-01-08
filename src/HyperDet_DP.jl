module HyperDet_DP

include("hyperdet_DP_DAG_forward_and_backward_sweep.jl")
using .Anchored_HyperDeterminant

export HyperDet_DP_Data, Fusion_Tensor, DP_DAG_Data
export compute_hyperdet_and_gradient, compute_hyperdet_under_forward_sweep_of_DAG!, compute_hyperdet_gradient_under_backward_sweep_of_DAG!


end # module HyperDet_DP
