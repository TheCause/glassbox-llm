use std::cell::RefCell;
use std::rc::Rc;

use crate::shape::{DType, Shape};
use crate::uop::{ConstValue, Graph, Op, UOpId, UOpNode};

/// Constructeur de graphe symbolique (façon ZML : construit l'IR sans allouer de données).
#[derive(Debug, Clone)]
pub struct Builder {
    graph: Rc<RefCell<Graph>>,
    next_slot: Rc<RefCell<usize>>,
}

impl Default for Builder {
    fn default() -> Self {
        Self::new()
    }
}

impl Builder {
    pub fn new() -> Self {
        Self {
            graph: Rc::new(RefCell::new(Graph::new())),
            next_slot: Rc::new(RefCell::new(0)),
        }
    }

    /// Déclare un tenseur d'entrée nommé avec sa `Shape` à axes nommés.
    pub fn param(&self, name: impl Into<String>, shape: Shape) -> Tensor {
        let mut slot_ref = self.next_slot.borrow_mut();
        let slot = *slot_ref;
        *slot_ref += 1;
        let id = self.graph.borrow_mut().add_node(UOpNode {
            op: Op::Param {
                slot,
                name: name.into(),
            },
            dtype: DType::F32,
            shape,
        });
        Tensor {
            id,
            graph: Rc::clone(&self.graph),
        }
    }

    /// Déclare une constante scalaire `f32`.
    pub fn scalar(&self, value: f32) -> Tensor {
        let id = self.graph.borrow_mut().add_node(UOpNode {
            op: Op::Const(ConstValue::f32(value)),
            dtype: DType::F32,
            shape: Shape::scalar(),
        });
        Tensor {
            id,
            graph: Rc::clone(&self.graph),
        }
    }

    /// Retourne un instantané immuable du graphe construit.
    pub fn snapshot_graph(&self) -> Graph {
        self.graph.borrow().clone()
    }
}

/// Tenseur symbolique à axes nommés (inspiré de `zml/tensor.zig`).
/// Ne contient aucune donnée mémoire : uniquement une référence vers un nœud `UOp`.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub id: UOpId,
    graph: Rc<RefCell<Graph>>,
}

impl Tensor {
    pub fn shape(&self) -> Shape {
        self.graph.borrow().node(self.id).shape.clone()
    }

    pub fn dtype(&self) -> DType {
        self.graph.borrow().node(self.id).dtype
    }

    fn push(&self, op: Op, dtype: DType, shape: Shape) -> Tensor {
        let id = self.graph.borrow_mut().add_node(UOpNode { op, dtype, shape });
        Tensor {
            id,
            graph: Rc::clone(&self.graph),
        }
    }

    fn binary(&self, rhs: &Tensor, build_op: impl FnOnce(UOpId, UOpId) -> Op) -> Tensor {
        assert!(
            Rc::ptr_eq(&self.graph, &rhs.graph),
            "Les deux tenseurs doivent appartenir au même Builder"
        );
        let lhs_dtype = self.dtype();
        let rhs_dtype = rhs.dtype();
        assert_eq!(
            lhs_dtype, rhs_dtype,
            "DType incompatibles : {lhs_dtype} vs {rhs_dtype} (pas de cast implicite)"
        );
        let shape = self
            .shape()
            .broadcast_with(&rhs.shape())
            .expect("Shapes incompatibles pour broadcast par nom d'axe");
        self.push(build_op(self.id, rhs.id), lhs_dtype, shape)
    }

    pub fn add(&self, rhs: &Tensor) -> Tensor {
        self.binary(rhs, Op::Add)
    }

    pub fn sub(&self, rhs: &Tensor) -> Tensor {
        self.binary(rhs, Op::Sub)
    }

    pub fn mul(&self, rhs: &Tensor) -> Tensor {
        self.binary(rhs, Op::Mul)
    }

    pub fn div(&self, rhs: &Tensor) -> Tensor {
        self.binary(rhs, Op::Div)
    }

    pub fn max(&self, rhs: &Tensor) -> Tensor {
        self.binary(rhs, Op::Max)
    }

    pub fn min(&self, rhs: &Tensor) -> Tensor {
        self.binary(rhs, Op::Min)
    }

    pub fn neg(&self) -> Tensor {
        self.push(Op::Neg(self.id), self.dtype(), self.shape())
    }

    pub fn exp(&self) -> Tensor {
        self.push(Op::Exp(self.id), self.dtype(), self.shape())
    }

    pub fn abs(&self) -> Tensor {
        self.push(Op::Abs(self.id), self.dtype(), self.shape())
    }

    pub fn round(&self) -> Tensor {
        self.push(Op::Round(self.id), self.dtype(), self.shape())
    }

    pub fn sqrt(&self) -> Tensor {
        self.push(Op::Sqrt(self.id), self.dtype(), self.shape())
    }

    /// RMSNorm sur un axe nommé : `x / sqrt(mean(x^2, axis) + eps)`.
    pub fn rms_norm(&self, axis: &str, eps: f32) -> Tensor {
        let size = self
            .shape()
            .axis_size(axis)
            .expect("Axe introuvable pour rms_norm") as f32;
        let dtype = self.dtype();
        let inv_n_id = self.graph.borrow_mut().add_node(UOpNode {
            op: Op::Const(ConstValue::f32(1.0 / size)),
            dtype,
            shape: Shape::scalar(),
        });
        let eps_id = self.graph.borrow_mut().add_node(UOpNode {
            op: Op::Const(ConstValue::f32(eps)),
            dtype,
            shape: Shape::scalar(),
        });
        let inv_n = Tensor {
            id: inv_n_id,
            graph: Rc::clone(&self.graph),
        };
        let eps_t = Tensor {
            id: eps_id,
            graph: Rc::clone(&self.graph),
        };
        let mean_sq = self.mul(self).sum(axis).mul(&inv_n);
        let denom = mean_sq.add(&eps_t).sqrt();
        self.div(&denom)
    }

    /// SiLU / Swish : `x / (1 + exp(-x))`.
    pub fn silu(&self) -> Tensor {
        let dtype = self.dtype();
        let one_id = self.graph.borrow_mut().add_node(UOpNode {
            op: Op::Const(ConstValue::f32(1.0)),
            dtype,
            shape: Shape::scalar(),
        });
        let one = Tensor {
            id: one_id,
            graph: Rc::clone(&self.graph),
        };
        self.div(&one.add(&self.neg().exp()))
    }

    pub fn clamp(&self, lo: f32, hi: f32) -> Tensor {
        let dtype = self.dtype();
        let lo_id = self.graph.borrow_mut().add_node(UOpNode {
            op: Op::Const(ConstValue::f32(lo)),
            dtype,
            shape: Shape::scalar(),
        });
        let hi_id = self.graph.borrow_mut().add_node(UOpNode {
            op: Op::Const(ConstValue::f32(hi)),
            dtype,
            shape: Shape::scalar(),
        });
        let shape = self.shape();
        let clamped_lo = self.push(Op::Max(self.id, lo_id), dtype, shape.clone());
        clamped_lo.push(Op::Min(clamped_lo.id, hi_id), dtype, shape)
    }

    /// Softmax numériquement stable le long d'un axe nommé :
    /// `exp(x - max(x, axis)) / sum(exp(x - max(x, axis)), axis)`.
    pub fn softmax(&self, axis: &str) -> Tensor {
        let max_v = self.max_reduce(axis);
        let shifted = self.sub(&max_v).exp();
        let denom = shifted.sum(axis);
        shifted.div(&denom)
    }

    pub fn relu(&self) -> Tensor {
        let dtype = self.dtype();
        let shape = self.shape();
        let zero_id = self.graph.borrow_mut().add_node(UOpNode {
            op: Op::Const(ConstValue::f32(0.0)),
            dtype,
            shape: Shape::scalar(),
        });
        self.push(Op::Max(self.id, zero_id), dtype, shape)
    }

    /// Réduction par somme sur un axe nommé (ex. `t.sum("in")`).
    pub fn sum(&self, axis: &str) -> Tensor {
        let (out_shape, size) = self
            .shape()
            .remove_axis(axis)
            .expect("Axe de réduction introuvable");
        self.push(
            Op::ReduceSum {
                src: self.id,
                axis: axis.to_string(),
                size,
            },
            self.dtype(),
            out_shape,
        )
    }

    /// Réduction par maximum sur un axe nommé.
    pub fn max_reduce(&self, axis: &str) -> Tensor {
        let (out_shape, size) = self
            .shape()
            .remove_axis(axis)
            .expect("Axe de réduction introuvable");
        self.push(
            Op::ReduceMax {
                src: self.id,
                axis: axis.to_string(),
                size,
            },
            self.dtype(),
            out_shape,
        )
    }

    /// Contraction / produit matriciel par nom d'axe (façon ZML `dot`) :
    /// broadcast par nom d'axe -> multiplication élémentaire -> réduction somme sur `contract_axis`.
    pub fn dot(&self, rhs: &Tensor, contract_axis: &str) -> Tensor {
        assert!(
            self.shape().axis_index(contract_axis).is_some()
                && rhs.shape().axis_index(contract_axis).is_some(),
            "L'axe de contraction '{contract_axis}' doit exister dans les deux tenseurs ({} et {})",
            self.shape(),
            rhs.shape()
        );
        self.mul(rhs).sum(contract_axis)
    }
}
