use super::*;
use std::time::{SystemTime, UNIX_EPOCH};

struct TempFile(PathBuf);

impl TempFile {
    fn new(tag: &str, bytes: &[u8]) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "atlas-prescribe-{}-{}-{}.bin",
            std::process::id(),
            nanos,
            tag
        ));
        std::fs::write(&path, bytes).expect("write temp stream");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn encode(chapters: &[Vec<u32>], vocab_size: u32) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(STREAM_MAGIC);
    bytes.extend_from_slice(&(chapters.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&vocab_size.to_le_bytes());
    for chapter in chapters {
        bytes.extend_from_slice(&(chapter.len() as u32).to_le_bytes());
        for id in chapter {
            bytes.extend_from_slice(&id.to_le_bytes());
        }
    }
    bytes
}

#[test]
fn roundtrip_and_sha() {
    let bytes = encode(&[vec![1, 2, 3], vec![], vec![7]], 16);
    let file = TempFile::new("ok", &bytes);
    let stream = read_token_stream(file.path()).expect("valid stream");
    assert_eq!(stream.vocab_size, 16);
    assert_eq!(stream.chapters, vec![vec![1, 2, 3], vec![], vec![7]]);
    assert_eq!(stream.n_bytes, bytes.len());
    assert_eq!(stream.sha256, hex::encode(Sha256::digest(&bytes)));
    assert_eq!(stream.sha256.len(), 64);
}

#[test]
fn bad_magic() {
    let mut bytes = encode(&[vec![1]], 4);
    bytes[..10].copy_from_slice(b"ATLSTREAM2");
    let file = TempFile::new("magic", &bytes);
    match read_token_stream(file.path()) {
        Err(StreamError::BadMagic { found, .. }) => {
            assert_eq!(&found, b"ATLSTREAM2");
        }
        other => panic!("应报 magic 错误，得到 {:?}", other),
    }
}

#[test]
fn truncated_chapter() {
    let mut bytes = encode(&[vec![1, 2, 3]], 8);
    // 把章节长度从 3 改成 5，文件里却只有 3 个 token。
    bytes[18..22].copy_from_slice(&5u32.to_le_bytes());
    let file = TempFile::new("truncated", &bytes);
    match read_token_stream(file.path()) {
        Err(StreamError::Truncated {
            needed, available, ..
        }) => {
            assert_eq!(needed, 20);
            assert_eq!(available, 12);
        }
        other => panic!("应报截断，得到 {:?}", other),
    }
}

#[test]
fn out_of_vocab() {
    let bytes = encode(&[vec![1, 9]], 4);
    let file = TempFile::new("oov", &bytes);
    match read_token_stream(file.path()) {
        Err(StreamError::OutOfVocab { id, vocab_size }) => {
            assert_eq!(id, 9);
            assert_eq!(vocab_size, 4);
        }
        other => panic!("应报越界，得到 {:?}", other),
    }
}

#[test]
fn trailing_bytes() {
    let mut bytes = encode(&[vec![1]], 4);
    bytes.push(0);
    let file = TempFile::new("trailing", &bytes);
    match read_token_stream(file.path()) {
        Err(StreamError::TrailingBytes { extra, .. }) => assert_eq!(extra, 1),
        other => panic!("应报多余字节，得到 {:?}", other),
    }
}
