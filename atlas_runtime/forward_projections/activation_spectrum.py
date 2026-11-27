"""Singular values of the measured activations, with columns on the last feature axis."""
import torch

from atlas_runtime.contract.generated import schema_id

output_schema = schema_id("activation_spectrum")
projection_metadata = {
    "input": "Finite floating-point observations of rank at least two, with features on the last axis.",
    "output": "Float64 singular values of the matrix formed by flattening the remaining axes into observations.",
    "required_options": [],
    "options": {"center_rows": "Subtract each feature's mean across the observations before computing the spectrum."},
}


@torch.no_grad()
def project(tensor,options):
    if set(options)-{"center_rows"} or type(options.get("center_rows",False)) is not bool:
        raise ValueError("center_rows must be a boolean")
    if tensor.ndim<2 or not tensor.numel() or not tensor.is_floating_point():
        raise ValueError("supply real observations with a last feature axis")
    matrix=tensor.detach().to(torch.float64).reshape(-1,tensor.shape[-1])
    if not torch.isfinite(matrix).all():
        raise ValueError("nonfinite activation matrix")
    centered=options.get("center_rows",False)
    if centered:
        matrix=matrix-matrix.mean(0)
    spectrum=torch.linalg.svdvals(matrix)
    return {"schema":output_schema,"matrix_shape":list(matrix.shape),"source_shape":list(tensor.shape),
            "feature_centered_across_rows":centered,"singular_values":spectrum.cpu().tolist(),
            "numeric_payload_bytes":spectrum.numel()*spectrum.element_size()}


project.cache_revision="atlas.activation_spectrum/1:fp64-svdvals-v1"
