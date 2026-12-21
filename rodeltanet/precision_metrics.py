import math
import torch
from .model import precision_policy_definition, block_precision_boundary

GATES = dict(
    logits_relative_l2=0.03, gradients_relative_l2=0.05, gradient_min_cosine=0.998, loss_abs=0.03
)


def tensor_metrics(actual, reference):
    a = actual.detach().cpu().double()
    b = reference.detach().cpu().double()
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    if not finite:
        return dict(relative_l2=None, max_abs=None, finite=False)
    difference = a - b
    return dict(
        relative_l2=float(difference.norm() / b.norm().clamp_min(1e-30)),
        max_abs=float(difference.abs().max()),
        finite=True,
    )


def gradient_metrics(model, reference):
    squared_reference = squared_error = squared_actual = dot = 0.0
    worst = []
    scalars = 0
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    if expected != set(reference):
        raise ValueError("Gradient reference parameter names differ")
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.grad is None:
            raise ValueError("Missing candidate gradient: " + name)
        actual = parameter.grad.detach().cpu().double()
        target = reference[name].double()
        if not bool(torch.isfinite(actual).all() and torch.isfinite(target).all()):
            return dict(
                relative_l2=None,
                cosine=None,
                finite=False,
                first_nonfinite_parameter=name,
                scalars_compared=scalars,
            )
        target_squared = float(target.square().sum())
        error_squared = float((actual - target).square().sum())
        squared_reference += target_squared
        squared_error += error_squared
        squared_actual += float(actual.square().sum())
        dot += float((actual * target).sum())
        scalars += actual.numel()
        if target_squared > 1e-12:
            worst.append(dict(name=name, relative_l2=math.sqrt(error_squared / target_squared)))
    return dict(
        relative_l2=math.sqrt(squared_error / max(squared_reference, 1e-30)),
        cosine=dot / max(math.sqrt(squared_actual * squared_reference), 1e-30),
        finite=True,
        scalars_compared=scalars,
        worst_parameters=sorted(worst, key=lambda row: row["relative_l2"], reverse=True)[:10],
    )


def gates_passed(metrics):
    logits, gradients = metrics["logits"], metrics["gradients"]
    return bool(
        logits["finite"]
        and gradients["finite"]
        and metrics["loss_abs"] is not None
        and logits["relative_l2"] <= GATES["logits_relative_l2"]
        and gradients["relative_l2"] <= GATES["gradients_relative_l2"]
        and gradients["cosine"] >= GATES["gradient_min_cosine"]
        and metrics["loss_abs"] <= GATES["loss_abs"]
    )


def precision_dtype_probes(model, policy):
    """Observe both sides of prefix4 and the final block, with legacy summaries."""
    observed, expected, handles = {}, {}, []
    indices = sorted(
        {
            0,
            min(3, len(model.model.layers) - 1),
            min(4, len(model.model.layers) - 1),
            len(model.model.layers) - 1,
        }
    )

    def hook(name):
        def record(module, inputs, output):
            observed[name] = str((output[0] if isinstance(output, tuple) else output).dtype)

        return record

    def probe(module, name, dtype):
        expected[name] = "torch." + dtype
        handles.append(module.register_forward_hook(hook(name)))

    for index in indices:
        layer = model.model.layers[index]
        boundary = block_precision_boundary(policy, index)
        prefix = "layers.%d." % index
        for module_name, label in [
            ("q_proj", "q_projection"),
            ("k_proj", "k_projection"),
            ("v_proj", "v_projection"),
        ]:
            probe(getattr(layer.attn, module_name), prefix + label, boundary["qkv_projection"])
        for module_name, label in [
            ("q_conv1d", "q_convolution"),
            ("k_conv1d", "k_convolution"),
            ("v_conv1d", "v_convolution"),
        ]:
            probe(getattr(layer.attn, module_name), prefix + label, boundary["short_conv_silu"])
        for module_name in ("a_proj", "b_proj", "a_atk_proj", "b_atk_proj"):
            if hasattr(layer.attn, module_name):
                probe(
                    getattr(layer.attn, module_name),
                    prefix + module_name,
                    boundary["scalar_gate_projection"],
                )
        probe(
            layer.attn.o_proj,
            prefix + "attention_output_projection",
            boundary["attention_output_projection"],
        )
        probe(layer.attn.o_norm, prefix + "attention_output_norm", boundary["normalization"])
        probe(layer.attn_norm, prefix + "attention_input_norm", boundary["normalization"])
        probe(layer.mlp_norm, prefix + "mlp_input_norm", boundary["normalization"])
        for module_name, label in [
            ("gate_proj", "mlp_gate"),
            ("up_proj", "mlp_up"),
            ("down_proj", "mlp_down"),
        ]:
            probe(getattr(layer.mlp, module_name), prefix + label, boundary["mlp_dense_activation"])
        probe(layer, prefix + "block_output", boundary["block_output"])
    probe(model.lm_head, "lm_head", precision_policy_definition(policy)["lm_head_dtype"])
    return handles, observed, expected
