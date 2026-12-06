use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/metal_bridge.m");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR manquant"));
        let obj_path = out_dir.join("metal_bridge.o");
        let lib_path = out_dir.join("libmetal_bridge.a");

        let status = Command::new("cc")
            .args([
                "-c",
                "-O2",
                "-ObjC",
                "-o",
                obj_path.to_str().unwrap(),
                "src/metal_bridge.m",
            ])
            .status()
            .expect("Impossible de compiler src/metal_bridge.m avec cc");
        assert!(status.success(), "Échec compilation metal_bridge.m");

        let ar_status = Command::new("ar")
            .args([
                "rcs",
                lib_path.to_str().unwrap(),
                obj_path.to_str().unwrap(),
            ])
            .status()
            .expect("Impossible d'archiver libmetal_bridge.a");
        assert!(ar_status.success(), "Échec ar libmetal_bridge.a");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=metal_bridge");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
}
