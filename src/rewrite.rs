use std::collections::HashMap;
use std::fmt;

use crate::uop::{format_op, ConstValue, Graph, Op, UOpId, UOpNode};

/// Une réécriture appliquée par le `PatternMatcher`, enregistrée pour le mode laboratoire.
#[derive(Debug, Clone)]
pub struct RewriteEvent {
    pub pass: usize,
    pub rule: &'static str,
    pub before: String,
    pub after: String,
}

impl fmt::Display for RewriteEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[passe {}] {:<18} : {}  ==>  {}",
            self.pass, self.rule, self.before, self.after
        )
    }
}

/// Résultat complet d'une session de réécriture.
#[derive(Debug, Clone)]
pub struct RewriteResult {
    pub graph: Graph,
    pub root: UOpId,
    pub events: Vec<RewriteEvent>,
    pub passes: usize,
}

type RuleFn = fn(&Graph, &UOpNode) -> Option<(&'static str, Rewritten)>;

enum Rewritten {
    /// Remplacer le nœud courant par un nœud déjà existant dans le nouveau graphe.
    Existing(UOpId),
    /// Remplacer le nœud courant par un nouveau nœud (op conservant dtype & shape).
    NewOp(Op),
}

/// Moteur de réécriture par motifs inspiré de `PatternMatcher` (`tinygrad/uop/ops.py`).
/// Applique les règles en bottom-up jusqu'au point fixe (ou `max_passes`).
pub struct PatternMatcher {
    rules: Vec<RuleFn>,
    max_passes: usize,
}

impl Default for PatternMatcher {
    fn default() -> Self {
        Self::standard()
    }
}

impl PatternMatcher {
    /// Ensemble de règles par défaut du jalon 0 :
    /// - pliage de constantes (`const_fold_*`)
    /// - identités algébriques (`add_zero`, `mul_one`, `mul_zero`, `sub_self`, `double_neg`)
    /// - idempotence (`idem_max_same`, `idem_relu`)
    /// - fusion FMA (`fuse_mul_add` : `a * b + c -> MulAcc(a, b, c)`)
    pub fn standard() -> Self {
        Self {
            rules: vec![
                rule_const_fold,
                rule_algebraic_identities,
                rule_idempotence,
                rule_fuse_mul_add,
            ],
            max_passes: 8,
        }
    }

    pub fn rewrite(&self, input: &Graph, root: UOpId) -> RewriteResult {
        let mut current_graph = input.clone();
        let mut current_root = root;
        let mut all_events = Vec::new();
        let mut passes = 0;

        for pass in 1..=self.max_passes {
            let mut next_graph = Graph::new();
            let mut map: HashMap<UOpId, UOpId> = HashMap::new();
            let mut changed = false;

            for old_id in current_graph.toposort(current_root) {
                let old_node = current_graph.node(old_id);
                let remapped_op = remap_op(&old_node.op, &map);
                let candidate = UOpNode {
                    op: remapped_op,
                    dtype: old_node.dtype,
                    shape: old_node.shape.clone(),
                };

                let mut matched = None;
                for rule in &self.rules {
                    if let Some((rule_name, replacement)) = rule(&next_graph, &candidate) {
                        matched = Some((rule_name, replacement));
                        break;
                    }
                }

                let new_id = match matched {
                    Some((rule_name, Rewritten::Existing(target_id))) => {
                        changed = true;
                        all_events.push(RewriteEvent {
                            pass,
                            rule: rule_name,
                            before: format_op(&candidate.op),
                            after: format!("{} ({})", target_id, format_op(&next_graph.node(target_id).op)),
                        });
                        target_id
                    }
                    Some((rule_name, Rewritten::NewOp(new_op))) => {
                        changed = true;
                        let after_str = format_op(&new_op);
                        let new_id = next_graph.add_node(UOpNode {
                            op: new_op,
                            dtype: candidate.dtype,
                            shape: candidate.shape.clone(),
                        });
                        all_events.push(RewriteEvent {
                            pass,
                            rule: rule_name,
                            before: format_op(&candidate.op),
                            after: format!("{new_id} ({after_str})"),
                        });
                        new_id
                    }
                    None => next_graph.add_node(candidate),
                };

                map.insert(old_id, new_id);
            }

            passes = pass;
            current_root = map[&current_root];
            current_graph = next_graph;

            if !changed {
                break;
            }
        }

        RewriteResult {
            graph: current_graph,
            root: current_root,
            events: all_events,
            passes,
        }
    }
}

fn remap_op(op: &Op, map: &HashMap<UOpId, UOpId>) -> Op {
    match op {
        Op::Param { slot, name } => Op::Param {
            slot: *slot,
            name: name.clone(),
        },
        Op::Const(v) => Op::Const(*v),
        Op::Neg(a) => Op::Neg(map[a]),
        Op::Exp(a) => Op::Exp(map[a]),
        Op::Abs(a) => Op::Abs(map[a]),
        Op::Round(a) => Op::Round(map[a]),
        Op::Sqrt(a) => Op::Sqrt(map[a]),
        Op::Add(a, b) => Op::Add(map[a], map[b]),
        Op::Sub(a, b) => Op::Sub(map[a], map[b]),
        Op::Mul(a, b) => Op::Mul(map[a], map[b]),
        Op::Div(a, b) => Op::Div(map[a], map[b]),
        Op::Max(a, b) => Op::Max(map[a], map[b]),
        Op::Min(a, b) => Op::Min(map[a], map[b]),
        Op::MulAcc(a, b, c) => Op::MulAcc(map[a], map[b], map[c]),
        Op::ReduceSum { src, axis, size } => Op::ReduceSum {
            src: map[src],
            axis: axis.clone(),
            size: *size,
        },
        Op::ReduceMax { src, axis, size } => Op::ReduceMax {
            src: map[src],
            axis: axis.clone(),
            size: *size,
        },
    }
}

fn const_f32(graph: &Graph, id: UOpId) -> Option<f32> {
    match graph.node(id).op {
        Op::Const(v) => v.as_f32(),
        _ => None,
    }
}

fn rule_const_fold(graph: &Graph, node: &UOpNode) -> Option<(&'static str, Rewritten)> {
    match node.op {
        Op::Neg(a) => {
            let va = const_f32(graph, a)?;
            Some(("const_fold_neg", Rewritten::NewOp(Op::Const(ConstValue::f32(-va)))))
        }
        Op::Add(a, b) => {
            let (va, vb) = (const_f32(graph, a)?, const_f32(graph, b)?);
            Some(("const_fold_add", Rewritten::NewOp(Op::Const(ConstValue::f32(va + vb)))))
        }
        Op::Sub(a, b) => {
            let (va, vb) = (const_f32(graph, a)?, const_f32(graph, b)?);
            Some(("const_fold_sub", Rewritten::NewOp(Op::Const(ConstValue::f32(va - vb)))))
        }
        Op::Mul(a, b) => {
            let (va, vb) = (const_f32(graph, a)?, const_f32(graph, b)?);
            Some(("const_fold_mul", Rewritten::NewOp(Op::Const(ConstValue::f32(va * vb)))))
        }
        Op::Div(a, b) => {
            let (va, vb) = (const_f32(graph, a)?, const_f32(graph, b)?);
            Some(("const_fold_div", Rewritten::NewOp(Op::Const(ConstValue::f32(va / vb)))))
        }
        Op::Max(a, b) => {
            let (va, vb) = (const_f32(graph, a)?, const_f32(graph, b)?);
            Some((
                "const_fold_max",
                Rewritten::NewOp(Op::Const(ConstValue::f32(va.max(vb)))),
            ))
        }
        Op::Min(a, b) => {
            let (va, vb) = (const_f32(graph, a)?, const_f32(graph, b)?);
            Some((
                "const_fold_min",
                Rewritten::NewOp(Op::Const(ConstValue::f32(va.min(vb)))),
            ))
        }
        Op::Abs(a) => {
            let va = const_f32(graph, a)?;
            Some((
                "const_fold_abs",
                Rewritten::NewOp(Op::Const(ConstValue::f32(va.abs()))),
            ))
        }
        Op::Round(a) => {
            let va = const_f32(graph, a)?;
            Some((
                "const_fold_round",
                Rewritten::NewOp(Op::Const(ConstValue::f32(va.round()))),
            ))
        }
        Op::Sqrt(a) => {
            let va = const_f32(graph, a)?;
            if va >= 0.0 {
                Some((
                    "const_fold_sqrt",
                    Rewritten::NewOp(Op::Const(ConstValue::f32(va.sqrt()))),
                ))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn rule_algebraic_identities(graph: &Graph, node: &UOpNode) -> Option<(&'static str, Rewritten)> {
    match node.op {
        Op::Add(a, b) => {
            if const_f32(graph, b) == Some(0.0) && graph.node(a).shape == node.shape {
                return Some(("add_zero_rhs", Rewritten::Existing(a)));
            }
            if const_f32(graph, a) == Some(0.0) && graph.node(b).shape == node.shape {
                return Some(("add_zero_lhs", Rewritten::Existing(b)));
            }
            None
        }
        Op::Sub(a, b) => {
            if const_f32(graph, b) == Some(0.0) && graph.node(a).shape == node.shape {
                return Some(("sub_zero", Rewritten::Existing(a)));
            }
            if a == b {
                return Some(("sub_self", Rewritten::NewOp(Op::Const(ConstValue::f32(0.0)))));
            }
            None
        }
        Op::Mul(a, b) => {
            if const_f32(graph, b) == Some(1.0) && graph.node(a).shape == node.shape {
                return Some(("mul_one_rhs", Rewritten::Existing(a)));
            }
            if const_f32(graph, a) == Some(1.0) && graph.node(b).shape == node.shape {
                return Some(("mul_one_lhs", Rewritten::Existing(b)));
            }
            if const_f32(graph, b) == Some(0.0) || const_f32(graph, a) == Some(0.0) {
                return Some(("mul_zero", Rewritten::NewOp(Op::Const(ConstValue::f32(0.0)))));
            }
            None
        }
        Op::Div(a, b) => {
            if const_f32(graph, b) == Some(1.0) && graph.node(a).shape == node.shape {
                return Some(("div_one", Rewritten::Existing(a)));
            }
            None
        }
        Op::Neg(a) => {
            if let Op::Neg(inner) = graph.node(a).op {
                return Some(("double_neg", Rewritten::Existing(inner)));
            }
            None
        }
        _ => None,
    }
}

fn rule_idempotence(graph: &Graph, node: &UOpNode) -> Option<(&'static str, Rewritten)> {
    if let Op::Max(a, b) = node.op {
        if a == b {
            return Some(("idem_max_same", Rewritten::Existing(a)));
        }
        // relu(relu(x)) == max(max(x, 0), 0) -> max(x, 0)
        if const_f32(graph, b) == Some(0.0) {
            if let Op::Max(_, inner_b) = graph.node(a).op {
                if const_f32(graph, inner_b) == Some(0.0) && graph.node(a).shape == node.shape {
                    return Some(("idem_relu", Rewritten::Existing(a)));
                }
            }
        }
    }
    None
}

fn rule_fuse_mul_add(graph: &Graph, node: &UOpNode) -> Option<(&'static str, Rewritten)> {
    if let Op::Add(lhs, rhs) = node.op {
        if let Op::Mul(a, b) = graph.node(lhs).op {
            return Some(("fuse_mul_add", Rewritten::NewOp(Op::MulAcc(a, b, rhs))));
        }
        if let Op::Mul(a, b) = graph.node(rhs).op {
            return Some(("fuse_mul_add", Rewritten::NewOp(Op::MulAcc(a, b, lhs))));
        }
    }
    None
}
