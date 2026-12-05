use std::env;
use std::ffi::OsStr;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

fn collect_sources(directory: &Path, sources: &mut Vec<PathBuf>) -> io::Result<()> {
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        let path = entry.path();
        if kind.is_dir() {
            collect_sources(&path, sources)?;
        } else if path.extension() == Some(OsStr::new("atlas"))
            && (kind.is_file() || (kind.is_symlink() && fs::metadata(&path)?.is_file()))
        {
            sources.push(path);
        }
    }
    Ok(())
}

fn main() -> io::Result<()> {
    println!("cargo:rerun-if-changed=formulas");
    let mut sources = Vec::new();
    collect_sources(Path::new("formulas"), &mut sources)?;
    sources.sort();
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    let mut generated = fs::File::create(out.join("shipped_formulas.rs"))?;
    writeln!(generated, "&[")?;
    let mut files = String::from("&[");
    for path in sources {
        let relative = path
            .to_str()
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("non-UTF-8 formula path {path:?}"),
                )
            })?
            .replace(std::path::MAIN_SEPARATOR, "/");
        writeln!(
            generated,
            "    include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/\", {relative:?})),"
        )?;
        files.push_str(&format!(
            "\n    ({relative:?}, include_str!(concat!(env!(\"CARGO_MANIFEST_DIR\"), \"/\", {relative:?}))),"
        ));
    }
    writeln!(generated, "]")?;
    files.push_str("\n]");
    let mut files_out = fs::File::create(out.join("shipped_files.rs"))?;
    writeln!(files_out, "{files}")
}
