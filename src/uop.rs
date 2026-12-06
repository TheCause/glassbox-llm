use std::collections::HashMap;
use std::fmt;

use crate::shape::{DType, Shape};

/// Identifiant compact d'un nœud dans le DAG `UOp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct UOpId(pub usize);

impl fmt::Display for UOpId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "%{}", self.0)
    }
}

/// Valeur constante hashable (représentation exacte par bits pour f32).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConstValue {
    F32(u32),
    I32(i32),
    Bool(bool),
}

impl ConstValue {
    pub fn f32(v: f32) -> Self {
        // Normalise -0.0 en +0.0 pour un hash-consing stable.
        let v = if v == 0.0 { 0.0 } else { v };
        Self::F32(v.to_bits())
    }

    pub fn as_f32(self) -> Option<f32> {
        match self {
            ConstValue::F32(bits) => Some(f32::from_bits(bits)),
            _ => None,
        }
    }

    pub fn dtype(self) -> DType {
        match self {
            ConstValue::F32(_) => DType::F32,
            ConstValue::I32(_) => DType::I32,
            ConstValue::Bool(_) => DType::Bool,
        }
    }
}

impl fmt::Display for ConstValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            ConstValue::F32(bits) => write!(f, "{:?}", f32::from_bits(bits)),
            ConstValue::I32(v) => write!(f, "{v}"),
            ConstValue::Bool(v) => write!(f, "{v}"),
        }
    }
}

/// Opérations primitives de l'IR `UOp` (inspirées de `tinygrad/uop/ops.py`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Op {
    /// Entrée externe (buffer mémoire fourni à l'exécution).
    Param { slot: usize, name: String },
    /// Constante scalaire.
    Const(ConstValue),
    /// Opérations unaires.
    Neg(UOpId),
    Exp(UOpId),
    Abs(UOpId),
    Round(UOpId),
    Sqrt(UOpId),
    /// Opérations binaires (alignées par nom d'axe).
    Add(UOpId, UOpId),
    Sub(UOpId, UOpId),
    Mul(UOpId, UOpId),
    Div(UOpId, UOpId),
    Max(UOpId, UOpId),
    Min(UOpId, UOpId),
    /// Fusion Multiply-Accumulate (`a * b + c`), produite par le PatternMatcher.
    MulAcc(UOpId, UOpId, UOpId),
    /// Réduction par somme sur un axe nommé (ex. contraction d'un produit matriciel).
    ReduceSum { src: UOpId, axis: String, size: usize },
    /// Réduction par maximum sur un axe nommé.
    ReduceMax { src: UOpId, axis: String, size: usize },
}

impl Op {
    pub fn inputs(&self) -> Vec<UOpId> {
        match *self {
            Op::Param { .. } | Op::Const(_) => vec![],
            Op::Neg(a) | Op::Exp(a) | Op::Abs(a) | Op::Round(a) | Op::Sqrt(a) => vec![a],
            Op::Add(a, b)
            | Op::Sub(a, b)
            | Op::Mul(a, b)
            | Op::Div(a, b)
            | Op::Max(a, b)
            | Op::Min(a, b) => {
                vec![a, b]
            }
            Op::MulAcc(a, b, c) => vec![a, b, c],
            Op::ReduceSum { src, .. } | Op::ReduceMax { src, .. } => vec![src],
        }
    }
}

/// Un nœud immuable du graphe `UOp`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UOpNode {
    pub op: Op,
    pub dtype: DType,
    pub shape: Shape,
}

/// DAG interné (hash-consing) de nœuds `UOp`.
#[derive(Debug, Clone, Default)]
pub struct Graph {
    nodes: Vec<UOpNode>,
    intern: HashMap<UOpNode, UOpId>,
}

impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Insère un nœud dans le DAG, ou réutilise l'ID existant s'il est identique.
    pub fn add_node(&mut self, node: UOpNode) -> UOpId {
        if let Some(&id) = self.intern.get(&node) {
            return id;
        }
        let id = UOpId(self.nodes.len());
        self.intern.insert(node.clone(), id);
        self.nodes.push(node);
        id
    }

    pub fn node(&self, id: UOpId) -> &UOpNode {
        &self.nodes[id.0]
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn all_nodes(&self) -> &[UOpNode] {
        &self.nodes
    }

    /// Retourne les nœuds accessibles depuis `root` en ordre topologique (feuilles d'abord).
    pub fn toposort(&self, root: UOpId) -> Vec<UOpId> {
        let mut visited = vec![false; self.nodes.len()];
        let mut order = Vec::new();
        self.dfs(root, &mut visited, &mut order);
        order
    }

    fn dfs(&self, id: UOpId, visited: &mut [bool], order: &mut Vec<UOpId>) {
        if visited[id.0] {
            return;
        }
        visited[id.0] = true;
        for child in self.nodes[id.0].op.inputs() {
            self.dfs(child, visited, order);
        }
        order.push(id);
    }

    /// Liste les paramètres (`Op::Param`) accessibles depuis `root`, triés par `slot`.
    pub fn params_for(&self, root: UOpId) -> Vec<(usize, String, UOpId)> {
        let mut params = Vec::new();
        for id in self.toposort(root) {
            if let Op::Param { slot, name } = &self.nodes[id.0].op {
                params.push((*slot, name.clone(), id));
            }
        }
        params.sort_by_key(|(slot, _, _)| *slot);
        params
    }

    /// Affiche l'IR accessible depuis `root` dans un format lisible pour le laboratoire.
    pub fn dump(&self, root: UOpId) -> String {
        let mut out = String::new();
        for id in self.toposort(root) {
            let n = self.node(id);
            let op_str = format_op(&n.op);
            let marker = if id == root { "  <-- output" } else { "" };
            out.push_str(&format!(
                "  {id:<4} = {op_str:<38} : {} {}{}\n",
                n.dtype, n.shape, marker
            ));
        }
        out
    }
}

pub fn format_op(op: &Op) -> String {
    match op {
        Op::Param { slot, name } => format!("PARAM(slot={slot}, name=\"{name}\")"),
        Op::Const(v) => format!("CONST({v})"),
        Op::Neg(a) => format!("NEG({a})"),
        Op::Exp(a) => format!("EXP({a})"),
        Op::Abs(a) => format!("ABS({a})"),
        Op::Round(a) => format!("ROUND({a})"),
        Op::Sqrt(a) => format!("SQRT({a})"),
        Op::Add(a, b) => format!("ADD({a}, {b})"),
        Op::Sub(a, b) => format!("SUB({a}, {b})"),
        Op::Mul(a, b) => format!("MUL({a}, {b})"),
        Op::Div(a, b) => format!("DIV({a}, {b})"),
        Op::Max(a, b) => format!("MAX({a}, {b})"),
        Op::Min(a, b) => format!("MIN({a}, {b})"),
        Op::MulAcc(a, b, c) => format!("MULACC({a}, {b}, {c})"),
        Op::ReduceSum { src, axis, size } => {
            format!("REDUCE_SUM({src}, axis=\"{axis}\", n={size})")
        }
        Op::ReduceMax { src, axis, size } => {
            format!("REDUCE_MAX({src}, axis=\"{axis}\", n={size})")
        }
    }
}
