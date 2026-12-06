use std::collections::HashMap;
use std::fmt::Write as _;

use crate::shape::Shape;
use crate::uop::{ConstValue, Graph, Op, UOpId};

/// Génère du code Metal Shading Language (MSL) lisible pour GPU Apple Silicon (M1/M4).
/// Chaque élément de sortie correspond à 1 thread GPU (`gid`), et chaque axe nommé ZML
/// est reconstruit explicitement (`uint i_<nom> = ...;`).
pub struct MetalRenderer;

impl MetalRenderer {
    pub fn render_headers() -> String {
        "#include <metal_stdlib>\nusing namespace metal;\n\n".to_string()
    }

    pub fn render(graph: &Graph, root: UOpId, fn_name: &str, total_inputs: usize) -> String {
        let mut src = Self::render_headers();
        src.push_str(&Self::render_function(graph, root, fn_name, total_inputs));
        src
    }

    pub fn render_program(kernels: &[(&Graph, UOpId, &str, usize)]) -> String {
        let mut src = Self::render_headers();
        for (i, (graph, root, fn_name, total_inputs)) in kernels.iter().enumerate() {
            if i > 0 {
                src.push('\n');
            }
            src.push_str(&Self::render_function(graph, *root, fn_name, *total_inputs));
        }
        src
    }

    pub fn render_function(
        graph: &Graph,
        root: UOpId,
        fn_name: &str,
        total_inputs: usize,
    ) -> String {
        let out_node = graph.node(root);
        let params = graph.params_for(root);
        let out_numel = out_node.shape.numel().max(1);

        let mut src = String::new();
        writeln!(
            src,
            "// Kernel Metal généré automatiquement par glassbox-llm (MetalRenderer)"
        )
        .unwrap();
        for (slot, name, id) in &params {
            writeln!(
                src,
                "//   buffer({slot}) = {name} : {}",
                graph.node(*id).shape
            )
            .unwrap();
        }
        writeln!(
            src,
            "//   buffer({total_inputs}) = out : {} {} ({out_numel} threads)",
            out_node.dtype, out_node.shape
        )
        .unwrap();

        writeln!(src, "kernel void {fn_name}(").unwrap();
        for (slot, name, _) in &params {
            let ident = sanitize_ident(name);
            writeln!(src, "    device const float* {ident} [[buffer({slot})]],").unwrap();
        }
        writeln!(src, "    device float* out [[buffer({total_inputs})]],").unwrap();
        writeln!(src, "    uint gid [[thread_position_in_grid]]) {{").unwrap();
        writeln!(src, "  if (gid >= {out_numel}u) return;").unwrap();

        // Décompose `gid` en coordonnées nommées ZML (`i_<axe>`).
        let mut env: HashMap<String, String> = HashMap::new();
        let strides = out_node.shape.strides();
        for (axis, stride) in out_node.shape.axes().iter().zip(strides.iter()) {
            let var = format!("i_{}", sanitize_ident(&axis.name));
            if axis.size == 1 {
                writeln!(src, "  uint {var} = 0u;").unwrap();
            } else if *stride == 1 {
                writeln!(src, "  uint {var} = gid % {}u;", axis.size).unwrap();
            } else {
                writeln!(src, "  uint {var} = (gid / {stride}u) % {}u;", axis.size).unwrap();
            }
            env.insert(axis.name.clone(), var);
        }

        let mut state = EmitState {
            graph,
            body: &mut src,
            next_tmp: 0,
        };
        let result_expr = state.emit_expr(root, &env, 1);
        writeln!(src, "  out[gid] = {result_expr};").unwrap();
        writeln!(src, "}}").unwrap();
        src
    }
}

struct EmitState<'a> {
    graph: &'a Graph,
    body: &'a mut String,
    next_tmp: usize,
}

impl<'a> EmitState<'a> {
    fn fresh(&mut self, prefix: &str) -> String {
        let name = format!("{prefix}_{}", self.next_tmp);
        self.next_tmp += 1;
        name
    }

    fn emit_expr(&mut self, id: UOpId, env: &HashMap<String, String>, indent: usize) -> String {
        let node = self.graph.node(id);
        match &node.op {
            Op::Param { name, .. } => {
                let ident = sanitize_ident(name);
                let idx = render_flat_index(&node.shape, env);
                format!("{ident}[{idx}]")
            }
            Op::Const(v) => render_const(*v),
            Op::Neg(a) => format!("(-({}))", self.emit_expr(*a, env, indent)),
            Op::Exp(a) => format!("exp({})", self.emit_expr(*a, env, indent)),
            Op::Abs(a) => format!("fabs({})", self.emit_expr(*a, env, indent)),
            Op::Round(a) => format!("round({})", self.emit_expr(*a, env, indent)),
            Op::Sqrt(a) => format!("sqrt({})", self.emit_expr(*a, env, indent)),
            Op::Add(a, b) => format!(
                "({} + {})",
                self.emit_expr(*a, env, indent),
                self.emit_expr(*b, env, indent)
            ),
            Op::Sub(a, b) => format!(
                "({} - {})",
                self.emit_expr(*a, env, indent),
                self.emit_expr(*b, env, indent)
            ),
            Op::Mul(a, b) => format!(
                "({} * {})",
                self.emit_expr(*a, env, indent),
                self.emit_expr(*b, env, indent)
            ),
            Op::Div(a, b) => format!(
                "({} / {})",
                self.emit_expr(*a, env, indent),
                self.emit_expr(*b, env, indent)
            ),
            Op::Max(a, b) => format!(
                "fmax({}, {})",
                self.emit_expr(*a, env, indent),
                self.emit_expr(*b, env, indent)
            ),
            Op::Min(a, b) => format!(
                "fmin({}, {})",
                self.emit_expr(*a, env, indent),
                self.emit_expr(*b, env, indent)
            ),
            Op::MulAcc(a, b, c) => format!(
                "fma({}, {}, {})",
                self.emit_expr(*a, env, indent),
                self.emit_expr(*b, env, indent),
                self.emit_expr(*c, env, indent)
            ),
            Op::ReduceSum { src, axis, size } => {
                let acc = self.fresh("acc");
                let rvar = format!("r_{}", sanitize_ident(axis));
                let pad = "  ".repeat(indent);
                writeln!(self.body, "{pad}float {acc} = 0.0f;").unwrap();
                writeln!(
                    self.body,
                    "{pad}for (uint {rvar} = 0u; {rvar} < {size}u; {rvar}++) {{"
                )
                .unwrap();

                let mut inner_env = env.clone();
                inner_env.insert(axis.clone(), rvar);
                let inner_expr = self.emit_expr(*src, &inner_env, indent + 1);
                writeln!(self.body, "{pad}  {acc} += {inner_expr};").unwrap();
                writeln!(self.body, "{pad}}}").unwrap();
                acc
            }
            Op::ReduceMax { src, axis, size } => {
                let acc = self.fresh("acc_max");
                let rvar = format!("r_{}", sanitize_ident(axis));
                let pad = "  ".repeat(indent);
                writeln!(self.body, "{pad}float {acc} = -3.402823466e+38f;").unwrap();
                writeln!(
                    self.body,
                    "{pad}for (uint {rvar} = 0u; {rvar} < {size}u; {rvar}++) {{"
                )
                .unwrap();

                let mut inner_env = env.clone();
                inner_env.insert(axis.clone(), rvar);
                let inner_expr = self.emit_expr(*src, &inner_env, indent + 1);
                writeln!(self.body, "{pad}  {acc} = fmax({acc}, {inner_expr});").unwrap();
                writeln!(self.body, "{pad}}}").unwrap();
                acc
            }
        }
    }
}

fn render_const(v: ConstValue) -> String {
    match v {
        ConstValue::F32(bits) => {
            let f = f32::from_bits(bits);
            if f.fract() == 0.0 {
                format!("{f:.1}f")
            } else {
                format!("{f}f")
            }
        }
        ConstValue::I32(i) => format!("{i}"),
        ConstValue::Bool(b) => if b { "1" } else { "0" }.to_string(),
    }
}

fn render_flat_index(shape: &Shape, env: &HashMap<String, String>) -> String {
    if shape.rank() == 0 {
        return "0u".to_string();
    }
    let strides = shape.strides();
    let mut terms = Vec::new();
    for (axis, stride) in shape.axes().iter().zip(strides.iter()) {
        if axis.size == 1 {
            continue;
        }
        let var = env.get(&axis.name).unwrap_or_else(|| {
            panic!(
                "Variable d'axe introuvable pour '{}' (env={env:?})",
                axis.name
            )
        });
        if *stride == 1 {
            terms.push(var.clone());
        } else {
            terms.push(format!("{var} * {stride}u"));
        }
    }
    if terms.is_empty() {
        "0u".to_string()
    } else {
        terms.join(" + ")
    }
}

fn sanitize_ident(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}
