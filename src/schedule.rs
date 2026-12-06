use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::{Duration, Instant};

use crate::render_c::CRenderer;
use crate::render_metal::MetalRenderer;
use crate::rewrite::{PatternMatcher, RewriteResult};
use crate::runtime::{eval_oracle, max_abs_diff, Buffer, CompiledProgram};
use crate::shape::Shape;
use crate::uop::{Graph, Op, UOpId, UOpNode};

/// Source d'une entrée d'un noyau ordonnancé.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelInput {
    /// Paramètre externe du graphe (indexé par son `slot` global).
    ExternalParam { slot: usize, name: String },
    /// Buffer intermédiaire produit par un noyau précédent `kernel_idx`.
    Intermediate { kernel_idx: usize },
}

/// Un noyau individuel produit par le Scheduler multi-noyaux.
#[derive(Debug, Clone)]
pub struct ScheduledKernel {
    pub index: usize,
    pub fn_name: String,
    pub inputs: Vec<KernelInput>,
    pub out_shape: Shape,
    pub raw_sub_graph: Graph,
    pub raw_sub_root: UOpId,
    pub rewrite: RewriteResult,
}

impl ScheduledKernel {
    pub fn output_bytes(&self) -> usize {
        self.out_shape.numel() * std::mem::size_of::<f32>()
    }
}

/// Plan complet de découpage d'un DAG `UOp` en noyaux exécutables.
#[derive(Debug, Clone)]
pub struct Schedule {
    pub kernels: Vec<ScheduledKernel>,
}

impl Schedule {
    /// Découpe le graphe en noyaux : chaque réduction (`ReduceSum` / `ReduceMax`) non-racine
    /// devient une frontière matérialisée en buffer intermédiaire, afin d'éviter le recalcul
    /// dans des chaînes comme `softmax` ou `Q @ K^T -> softmax -> @ V`.
    pub fn build(graph: &Graph, root: UOpId) -> Self {
        let topo = graph.toposort(root);
        let mut boundary_to_kidx: HashMap<UOpId, usize> = HashMap::new();
        let mut boundaries: Vec<UOpId> = Vec::new();

        for &id in &topo {
            let is_reduce = matches!(
                graph.node(id).op,
                Op::ReduceSum { .. } | Op::ReduceMax { .. }
            );
            if id == root || is_reduce {
                boundary_to_kidx.insert(id, boundaries.len());
                boundaries.push(id);
            }
        }

        let matcher = PatternMatcher::standard();
        let mut kernels = Vec::with_capacity(boundaries.len());

        for (k_idx, &boundary_id) in boundaries.iter().enumerate() {
            let mut sub_graph = Graph::new();
            let mut inputs: Vec<KernelInput> = Vec::new();
            let mut visited: HashMap<UOpId, UOpId> = HashMap::new();

            let sub_root = extract_subgraph(
                graph,
                boundary_id,
                boundary_id,
                &boundary_to_kidx,
                &mut sub_graph,
                &mut inputs,
                &mut visited,
            );

            let rewrite = matcher.rewrite(&sub_graph, sub_root);
            let out_shape = rewrite.graph.node(rewrite.root).shape.clone();

            kernels.push(ScheduledKernel {
                index: k_idx,
                fn_name: format!("kernel_{k_idx}"),
                inputs,
                out_shape,
                raw_sub_graph: sub_graph,
                raw_sub_root: sub_root,
                rewrite,
            });
        }

        Self { kernels }
    }

    /// Mémoire totale des buffers intermédiaires (hors sortie finale), en octets.
    pub fn intermediate_bytes(&self) -> usize {
        if self.kernels.len() <= 1 {
            return 0;
        }
        self.kernels[..self.kernels.len() - 1]
            .iter()
            .map(|k| k.output_bytes())
            .sum()
    }

    /// Génère le fichier C complet contenant tous les noyaux du plan.
    pub fn render_c(&self) -> String {
        let specs: Vec<(&Graph, UOpId, &str)> = self
            .kernels
            .iter()
            .map(|k| (&k.rewrite.graph, k.rewrite.root, k.fn_name.as_str()))
            .collect();
        CRenderer::render_program(&specs)
    }

    /// Génère le fichier Metal Shading Language (MSL) complet contenant tous les noyaux du plan.
    pub fn render_metal(&self) -> String {
        let specs: Vec<(&Graph, UOpId, &str, usize)> = self
            .kernels
            .iter()
            .map(|k| {
                (
                    &k.rewrite.graph,
                    k.rewrite.root,
                    k.fn_name.as_str(),
                    k.inputs.len(),
                )
            })
            .collect();
        MetalRenderer::render_program(&specs)
    }
}

fn extract_subgraph(
    full: &Graph,
    id: UOpId,
    current_boundary: UOpId,
    boundary_to_kidx: &HashMap<UOpId, usize>,
    sub: &mut Graph,
    inputs: &mut Vec<KernelInput>,
    visited: &mut HashMap<UOpId, UOpId>,
) -> UOpId {
    if let Some(&mapped) = visited.get(&id) {
        return mapped;
    }

    let node = full.node(id);

    // Frontière d'un noyau précédent -> devient un paramètre `buf_k<prev>` du noyau courant.
    if id != current_boundary {
        if let Some(&prev_k) = boundary_to_kidx.get(&id) {
            let local_slot = inputs.len();
            inputs.push(KernelInput::Intermediate { kernel_idx: prev_k });
            let sub_id = sub.add_node(UOpNode {
                op: Op::Param {
                    slot: local_slot,
                    name: format!("buf_k{prev_k}"),
                },
                dtype: node.dtype,
                shape: node.shape.clone(),
            });
            visited.insert(id, sub_id);
            return sub_id;
        }
    }

    let new_op = match &node.op {
        Op::Param { slot, name } => {
            let local_slot = inputs.len();
            inputs.push(KernelInput::ExternalParam {
                slot: *slot,
                name: name.clone(),
            });
            Op::Param {
                slot: local_slot,
                name: name.clone(),
            }
        }
        Op::Const(v) => Op::Const(*v),
        Op::Neg(a) => Op::Neg(extract_subgraph(full, *a, current_boundary, boundary_to_kidx, sub, inputs, visited)),
        Op::Exp(a) => Op::Exp(extract_subgraph(full, *a, current_boundary, boundary_to_kidx, sub, inputs, visited)),
        Op::Abs(a) => Op::Abs(extract_subgraph(full, *a, current_boundary, boundary_to_kidx, sub, inputs, visited)),
        Op::Round(a) => Op::Round(extract_subgraph(full, *a, current_boundary, boundary_to_kidx, sub, inputs, visited)),
        Op::Sqrt(a) => Op::Sqrt(extract_subgraph(full, *a, current_boundary, boundary_to_kidx, sub, inputs, visited)),
        Op::Add(a, b) => Op::Add(
            extract_subgraph(full, *a, current_boundary, boundary_to_kidx, sub, inputs, visited),
            extract_subgraph(full, *b, current_boundary, boundary_to_kidx, sub, inputs, visited),
        ),
        Op::Sub(a, b) => Op::Sub(
            extract_subgraph(full, *a, current_boundary, boundary_to_kidx, sub, inputs, visited),
            extract_subgraph(full, *b, current_boundary, boundary_to_kidx, sub, inputs, visited),
        ),
        Op::Mul(a, b) => Op::Mul(
            extract_subgraph(full, *a, current_boundary, boundary_to_kidx, sub, inputs, visited),
            extract_subgraph(full, *b, current_boundary, boundary_to_kidx, sub, inputs, visited),
        ),
        Op::Div(a, b) => Op::Div(
            extract_subgraph(full, *a, current_boundary, boundary_to_kidx, sub, inputs, visited),
            extract_subgraph(full, *b, current_boundary, boundary_to_kidx, sub, inputs, visited),
        ),
        Op::Max(a, b) => Op::Max(
            extract_subgraph(full, *a, current_boundary, boundary_to_kidx, sub, inputs, visited),
            extract_subgraph(full, *b, current_boundary, boundary_to_kidx, sub, inputs, visited),
        ),
        Op::Min(a, b) => Op::Min(
            extract_subgraph(full, *a, current_boundary, boundary_to_kidx, sub, inputs, visited),
            extract_subgraph(full, *b, current_boundary, boundary_to_kidx, sub, inputs, visited),
        ),
        Op::MulAcc(a, b, c) => Op::MulAcc(
            extract_subgraph(full, *a, current_boundary, boundary_to_kidx, sub, inputs, visited),
            extract_subgraph(full, *b, current_boundary, boundary_to_kidx, sub, inputs, visited),
            extract_subgraph(full, *c, current_boundary, boundary_to_kidx, sub, inputs, visited),
        ),
        Op::ReduceSum { src, axis, size } => Op::ReduceSum {
            src: extract_subgraph(full, *src, current_boundary, boundary_to_kidx, sub, inputs, visited),
            axis: axis.clone(),
            size: *size,
        },
        Op::ReduceMax { src, axis, size } => Op::ReduceMax {
            src: extract_subgraph(full, *src, current_boundary, boundary_to_kidx, sub, inputs, visited),
            axis: axis.clone(),
            size: *size,
        },
    };

    let sub_id = sub.add_node(UOpNode {
        op: new_op,
        dtype: node.dtype,
        shape: node.shape.clone(),
    });
    visited.insert(id, sub_id);
    sub_id
}

/// Rapport complet d'exécution multi-noyaux (pour `softmax`, `Attention`, `EngineModel<Brick>`).
pub struct ScheduledLabReport {
    pub title: String,
    pub raw_graph: Graph,
    pub raw_root: UOpId,
    pub schedule: Schedule,
    pub c_source: String,
    pub compile_time: Duration,
    pub exec_time: Duration,
    pub output: Buffer,
    pub oracle: Buffer,
    pub max_abs_error: f32,
}

impl ScheduledLabReport {
    pub fn run(
        title: impl Into<String>,
        raw_graph: Graph,
        raw_root: UOpId,
        external_inputs: &[&Buffer],
    ) -> Result<Self, String> {
        let title = title.into();
        let schedule = Schedule::build(&raw_graph, raw_root);
        let c_source = schedule.render_c();
        let fn_names: Vec<String> = schedule.kernels.iter().map(|k| k.fn_name.clone()).collect();

        let program = CompiledProgram::compile(&c_source, &fn_names)?;

        let t0 = Instant::now();
        let mut results: Vec<Buffer> = Vec::with_capacity(schedule.kernels.len());
        for k in &schedule.kernels {
            let k_inputs: Vec<&Buffer> = k
                .inputs
                .iter()
                .map(|inp| match inp {
                    KernelInput::ExternalParam { slot, .. } => external_inputs[*slot],
                    KernelInput::Intermediate { kernel_idx } => &results[*kernel_idx],
                })
                .collect();
            let mut out = Buffer::zeros(k.out_shape.clone());
            program.call_kernel(k.index, &k_inputs, &mut out);
            results.push(out);
        }
        let exec_time = t0.elapsed();
        let output = results.pop().expect("au moins un noyau");

        let oracle = eval_oracle(&raw_graph, raw_root, external_inputs);
        let max_abs_error = max_abs_diff(&output, &oracle);

        Ok(Self {
            title,
            raw_graph,
            raw_root,
            schedule,
            c_source,
            compile_time: program.compile_time,
            exec_time,
            output,
            oracle,
            max_abs_error,
        })
    }

    pub fn render_summary(&self) -> String {
        let mut s = String::new();
        let bar = "========================================================================";
        writeln!(s, "{bar}").unwrap();
        writeln!(s, "LABORATOIRE MULTI-NOYAUX — {}", self.title).unwrap();
        writeln!(s, "{bar}").unwrap();
        writeln!(
            s,
            "  IR UOp brut          : {} nœuds",
            self.raw_graph.toposort(self.raw_root).len()
        )
        .unwrap();
        writeln!(
            s,
            "  Plan d'exécution     : {} noyau(x), buffers intermédiaires = {} octets",
            self.schedule.kernels.len(),
            self.schedule.intermediate_bytes()
        )
        .unwrap();
        for k in &self.schedule.kernels {
            let ins: Vec<String> = k
                .inputs
                .iter()
                .map(|i| match i {
                    KernelInput::ExternalParam { name, .. } => name.clone(),
                    KernelInput::Intermediate { kernel_idx } => format!("buf_k{kernel_idx}"),
                })
                .collect();
            writeln!(
                s,
                "    - {}({}) -> {} ({} o, {} réécritures)",
                k.fn_name,
                ins.join(", "),
                k.out_shape,
                k.output_bytes(),
                k.rewrite.events.len()
            )
            .unwrap();
        }
        writeln!(
            s,
            "  Compilation / Exec   : {:.2?} / {:.2?}",
            self.compile_time, self.exec_time
        )
        .unwrap();
        writeln!(
            s,
            "  Écart max vs oracle  : {:.3e}",
            self.max_abs_error
        )
        .unwrap();
        writeln!(s, "{bar}").unwrap();
        s
    }
}
