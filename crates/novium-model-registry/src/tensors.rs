//! Resolve semantic tensor roles to concrete GGUF names for a layer/expert.

use std::collections::HashMap;

use crate::spec::lookup;

/// The semantic roles always resolved when their template is non-empty.
pub const CORE_ROLES: &[&str] = &[
    "embed",
    "attn_norm",
    "ffn_norm",
    "q",
    "k",
    "v",
    "o",
    "gate",
    "up",
    "down",
    "final_norm",
    "output",
];

/// Roles emitted for MoE families in addition to the core roles.
pub const EXPERT_ROLES: &[&str] = &["expert_gate", "expert_up", "expert_down", "expert_router"];

/// Replace each `{}` in `pattern` with the next value from `values`.
fn instantiate(pattern: &str, values: &[&str]) -> String {
    if !pattern.contains("{}") {
        return pattern.to_owned();
    }

    let mut out = String::with_capacity(pattern.len());
    let mut rest = pattern;
    let mut index = 0;
    while let Some(pos) = rest.find("{}") {
        out.push_str(&rest[..pos]);
        if let Some(value) = values.get(index) {
            out.push_str(value);
        }
        index += 1;
        rest = &rest[pos + 2..];
    }
    out.push_str(rest);
    out
}

/// Resolve an architecture's tensor templates into concrete names for one
/// layer (and, for MoE families, one optional expert).
///
/// Returns a map of semantic role to tensor name. `expert_router` is present
/// for every MoE family; `expert_gate`/`expert_up`/`expert_down` require an
/// expert index to be supplied.
pub fn resolve(arch: &str, layer: usize, expert: Option<usize>) -> Option<HashMap<String, String>> {
    let spec = lookup(arch)?;
    let layer_str = layer.to_string();
    let names = &spec.names;
    let mut out = HashMap::new();

    let core: [(&str, &str); 12] = [
        ("embed", &names.embed),
        ("attn_norm", &names.attn_norm),
        ("ffn_norm", &names.ffn_norm),
        ("q", &names.q),
        ("k", &names.k),
        ("v", &names.v),
        ("o", &names.o),
        ("gate", &names.gate),
        ("up", &names.up),
        ("down", &names.down),
        ("final_norm", &names.final_norm),
        ("output", &names.output),
    ];
    for (role, pattern) in core {
        let args: &[&str] = if pattern.contains("{}") {
            &[&layer_str]
        } else {
            &[]
        };
        let name = instantiate(pattern, args);
        if !name.is_empty() {
            out.insert(role.to_owned(), name);
        }
    }

    if spec.supports_moe {
        out.insert(
            "expert_router".to_owned(),
            instantiate(&names.expert_router, &[&layer_str]),
        );
        if let Some(expert) = expert {
            let expert_str = expert.to_string();
            let expert_roles: [(&str, &str); 3] = [
                ("expert_gate", &names.expert_gate),
                ("expert_up", &names.expert_up),
                ("expert_down", &names.expert_down),
            ];
            for (role, pattern) in expert_roles {
                out.insert(
                    role.to_owned(),
                    instantiate(pattern, &[&layer_str, &expert_str]),
                );
            }
        }
    }

    Some(out)
}
