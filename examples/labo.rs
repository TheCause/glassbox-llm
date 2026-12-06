use glassbox_llm::runtime::Buffer;
use glassbox_llm::shape::Shape;
use glassbox_llm::tensor::Builder;
use glassbox_llm::LabReport;

fn main() -> Result<(), String> {
    // Expérience 1 : couche linéaire nommée `y = relu(x @ w + b)` avec bruit algébrique
    // pour observer le PatternMatcher à l'œuvre sur toute la pile.
    {
        let b = Builder::new();
        let x = b.param("x", Shape::new([("batch", 2), ("in", 3)]));
        let w = b.param("w", Shape::new([("in", 3), ("out", 4)]));
        let bias = b.param("bias", Shape::new([("out", 4)]));

        let one_plus_zero = b.scalar(1.0).add(&b.scalar(0.0));
        let zero = b.scalar(0.0);

        // Contraction par nom d'axe "in" (façon ZML), puis bruit volontaire simplifié par le PatternMatcher.
        let linear = x.dot(&w, "in").mul(&one_plus_zero).add(&bias).add(&zero);
        let y = linear.relu().relu();

        let x_buf = Buffer::new(
            Shape::new([("batch", 2), ("in", 3)]),
            vec![1.0, -2.0, 3.0, 0.5, 4.0, -1.0],
        );
        let w_buf = Buffer::new(
            Shape::new([("in", 3), ("out", 4)]),
            vec![
                1.0, 0.0, -1.0, 2.0, // in=0
                0.5, 2.0, 1.0, -1.0, // in=1
                -1.0, 1.0, 0.5, 0.0, // in=2
            ],
        );
        let bias_buf = Buffer::new(Shape::new([("out", 4)]), vec![0.25, -1.0, 0.5, -2.0]);

        let report = LabReport::run(
            "Couche linéaire nommée : relu(relu((x @ w) * (1 + 0) + bias + 0))",
            &b,
            &y,
            &[&x_buf, &w_buf, &bias_buf],
        )?;
        println!("{}", report.render_report());
    }

    // Expérience 2 : fusion FMA (`a * b + c -> MulAcc -> fmaf`) avec broadcast par nom d'axe.
    {
        let b = Builder::new();
        let a = b.param("a", Shape::new([("row", 2), ("col", 3)]));
        let scale = b.param("scale", Shape::new([("col", 3)]));
        let shift = b.param("shift", Shape::new([("row", 2)]));

        let y = a.mul(&scale).add(&shift);

        let a_buf = Buffer::new(
            Shape::new([("row", 2), ("col", 3)]),
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        );
        let scale_buf = Buffer::new(Shape::new([("col", 3)]), vec![2.0, 0.5, -1.0]);
        let shift_buf = Buffer::new(Shape::new([("row", 2)]), vec![10.0, -10.0]);

        let report = LabReport::run(
            "Fusion FMA + broadcast par nom d'axe : a[row,col] * scale[col] + shift[row]",
            &b,
            &y,
            &[&a_buf, &scale_buf, &shift_buf],
        )?;
        println!("{}", report.render_report());
    }

    Ok(())
}
