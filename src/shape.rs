use std::fmt;

/// Précision numérique explicite (jamais modifiée silencieusement).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    I32,
    Bool,
}

impl DType {
    pub fn c_type(self) -> &'static str {
        match self {
            DType::F32 => "float",
            DType::I32 => "int",
            DType::Bool => "int",
        }
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DType::F32 => write!(f, "f32"),
            DType::I32 => write!(f, "i32"),
            DType::Bool => write!(f, "bool"),
        }
    }
}

/// Un axe nommé façon ZML (ex. `batch: 2`, `in: 3`, `out: 4`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Axis {
    pub name: String,
    pub size: usize,
}

impl Axis {
    pub fn new(name: impl Into<String>, size: usize) -> Self {
        let name = name.into();
        assert!(!name.is_empty(), "Un nom d'axe ne peut pas être vide");
        assert!(size > 0, "La taille de l'axe '{name}' doit être > 0");
        Self { name, size }
    }
}

impl fmt::Display for Axis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.name, self.size)
    }
}

/// Forme d'un tenseur à axes nommés.
/// Chaque nom d'axe est unique dans une `Shape`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct Shape {
    axes: Vec<Axis>,
}

impl Shape {
    pub fn scalar() -> Self {
        Self { axes: Vec::new() }
    }

    pub fn new(axes: impl IntoIterator<Item = (&'static str, usize)>) -> Self {
        let mut out = Vec::new();
        for (name, size) in axes {
            assert!(
                !out.iter().any(|a: &Axis| a.name == name),
                "Axe dupliqué '{name}' dans la Shape"
            );
            out.push(Axis::new(name, size));
        }
        Self { axes: out }
    }

    pub fn from_axes(axes: Vec<Axis>) -> Self {
        for (i, a) in axes.iter().enumerate() {
            assert!(
                !axes[..i].iter().any(|prev| prev.name == a.name),
                "Axe dupliqué '{}' dans la Shape",
                a.name
            );
        }
        Self { axes }
    }

    pub fn axes(&self) -> &[Axis] {
        &self.axes
    }

    pub fn rank(&self) -> usize {
        self.axes.len()
    }

    pub fn numel(&self) -> usize {
        self.axes.iter().map(|a| a.size).product()
    }

    pub fn axis_index(&self, name: &str) -> Option<usize> {
        self.axes.iter().position(|a| a.name == name)
    }

    pub fn axis_size(&self, name: &str) -> Option<usize> {
        self.axes.iter().find(|a| a.name == name).map(|a| a.size)
    }

    /// Strides row-major (C-contigus) associés à chaque axe.
    pub fn strides(&self) -> Vec<usize> {
        let mut strides = vec![1; self.axes.len()];
        let mut acc = 1usize;
        for i in (0..self.axes.len()).rev() {
            strides[i] = acc;
            acc *= self.axes[i].size;
        }
        strides
    }

    /// Broadcast par nom d'axe (façon ZML) :
    /// - Les axes de même nom doivent avoir la même taille (ou 1).
    /// - Les axes présents uniquement dans `other` sont ajoutés dans l'ordre.
    pub fn broadcast_with(&self, other: &Shape) -> Result<Shape, String> {
        let mut merged = self.axes.clone();
        for axis in &other.axes {
            if let Some(existing) = merged.iter_mut().find(|a| a.name == axis.name) {
                if existing.size == axis.size {
                    continue;
                } else if existing.size == 1 {
                    existing.size = axis.size;
                } else if axis.size == 1 {
                    continue;
                } else {
                    return Err(format!(
                        "Incompatibilité sur l'axe '{}' : {} vs {}",
                        axis.name, existing.size, axis.size
                    ));
                }
            } else {
                merged.push(axis.clone());
            }
        }
        Ok(Shape { axes: merged })
    }

    /// Retourne une nouvelle `Shape` sans l'axe `name` (utilisé après une réduction).
    pub fn remove_axis(&self, name: &str) -> Result<(Shape, usize), String> {
        let Some(pos) = self.axis_index(name) else {
            return Err(format!(
                "Axe '{name}' introuvable dans la shape {self}"
            ));
        };
        let mut axes = self.axes.clone();
        let removed = axes.remove(pos);
        Ok((Shape { axes }, removed.size))
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[")?;
        for (i, a) in self.axes.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{a}")?;
        }
        write!(f, "]")
    }
}
