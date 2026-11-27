//! Two bounded local segments preserve recent observations across monitor/host restarts.

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use super::{retain, WINDOW};
use atlas_core::dynamics::DynamicsFrame;

pub(super) struct Journal {
    dir: PathBuf,
    file: Option<File>,
    rows: usize,
}

impl Journal {
    pub fn open(root: &Path, events: &mut VecDeque<DynamicsFrame>) -> io::Result<Self> {
        let dir = root.join("dynamics");
        fs::create_dir_all(&dir)?;
        read_segment(&dir.join("previous.ndjson"), events, false)?;
        let current = dir.join("current.ndjson");
        let rows = read_segment(&current, events, true)?;
        let file = OpenOptions::new().append(true).create(true).open(current)?;
        Ok(Self {
            dir,
            file: Some(file),
            rows,
        })
    }

    pub fn append(&mut self, frame: &DynamicsFrame) -> io::Result<()> {
        if self.rows >= WINDOW {
            self.file.take(); // Release the Windows handle before replacing the older segment.
            let current = self.dir.join("current.ndjson");
            fs::rename(&current, self.dir.join("previous.ndjson"))?;
            self.file = Some(
                OpenOptions::new()
                    .create_new(true)
                    .append(true)
                    .open(current)?,
            );
            self.rows = 0;
        }
        let mut bytes = serde_json::to_vec(frame)?;
        bytes.push(b'\n');
        self.file
            .as_mut()
            .expect("journal open")
            .write_all(&bytes)?;
        self.rows += 1;
        Ok(())
    }
}

fn read_segment(
    path: &Path,
    events: &mut VecDeque<DynamicsFrame>,
    writable_tail: bool,
) -> io::Result<usize> {
    let file = match OpenOptions::new()
        .read(true)
        .write(writable_tail)
        .open(path)
    {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    };
    let mut reader = BufReader::new(file);
    let mut bytes = Vec::new();
    let (mut rows, mut committed) = (0, 0u64);
    loop {
        bytes.clear();
        let len = reader.read_until(b'\n', &mut bytes)?;
        if len == 0 {
            break;
        }
        if !bytes.ends_with(b"\n") && writable_tail {
            // Only a newline-committed record is available for replay.
            reader.get_ref().set_len(committed)?;
            break;
        }
        let frame: DynamicsFrame = serde_json::from_slice(&bytes)?;
        if frame.seq == 0
            || frame.seq == u64::MAX
            || frame.session.is_empty()
            || frame.model.is_empty()
            || events
                .back()
                .is_some_and(|prev| prev.seq.checked_add(1) != Some(frame.seq))
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("事件流缺少有效的连续回执：{}", path.display()),
            ));
        }
        retain(events, frame);
        committed += len as u64;
        rows += 1;
    }
    Ok(rows)
}
