use std::fmt::Write as _;
use std::path::PathBuf;

fn main() {
    let source_path = "shaders/fill.wgsl";
    println!("cargo:rerun-if-changed={source_path}");
    let source = std::fs::read_to_string(source_path).expect("read shader");
    let module = naga::front::wgsl::parse_str(&source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::IMMEDIATES,
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("shader validation: {e:?}"));

    let mut out = String::new();
    for (constant, stage, entry) in [
        ("FILL_VS", naga::ShaderStage::Vertex, "vs"),
        ("FILL_FS", naga::ShaderStage::Fragment, "fs"),
    ] {
        let words = naga::back::spv::write_vec(
            &module,
            &info,
            &naga::back::spv::Options::default(),
            Some(&naga::back::spv::PipelineOptions {
                shader_stage: stage,
                entry_point: entry.into(),
            }),
        )
        .expect("write SPIR-V");
        writeln!(out, "pub const {constant}: &[u32] = &{words:?};").unwrap();
    }
    let dest = PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("shaders.rs");
    std::fs::write(dest, out).expect("write shaders.rs");
}
