// Binary shard writer for .sfraw format.
//
// Format:
//   magic:    b"SFRAW" (5 bytes)
//   version:  u32 LE (4 bytes)
//   n_pos:    u32 LE (4 bytes)
//   For each position:
//     value:    f32 LE (4 bytes) - game result (1=WhiteWin, -1=BlackWin, 0=Draw)
//     fen_len:  u8 (1 byte)
//     fen:      [u8; fen_len] - ASCII FEN string
//     move_len: u8 (1 byte)
//     move_uci: [u8; move_len] - UCI move string (e.g. "e2e4", "e7e8q")
//     side:     u8 (1 byte, 1=White, 0=Black)

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const SFRAW_MAGIC: &[u8; 5] = b"SFRAW";
pub const SFRAW_VERSION: u32 = 1;

/// A single position record ready for writing.
#[derive(Clone)]
pub struct PositionRecord {
    pub value: f32,
    pub fen: String,
    pub move_uci: String,
    pub side_white: bool,
}

pub struct ShardWriter {
    output_dir: String,
    prefix: String,
    positions_per_shard: usize,
    buffer: Vec<PositionRecord>,
    current_shard_idx: u32,
}

impl ShardWriter {
    pub fn new(output_dir: &str, prefix: &str, positions_per_shard: usize, start_shard_idx: u32) -> Self {
        ShardWriter {
            output_dir: output_dir.to_string(),
            prefix: prefix.to_string(),
            positions_per_shard,
            buffer: Vec::with_capacity(positions_per_shard),
            current_shard_idx: start_shard_idx,
        }
    }

    /// Add a position to the buffer. Returns the shard path if a shard was flushed.
    pub fn push(&mut self, record: PositionRecord) -> Result<Option<String>, String> {
        self.buffer.push(record);
        if self.buffer.len() >= self.positions_per_shard {
            let path = self.flush_current()?;
            Ok(Some(path))
        } else {
            Ok(None)
        }
    }

    /// Flush all remaining buffered positions to a shard. Returns the path.
    pub fn flush_current(&mut self) -> Result<String, String> {
        if self.buffer.is_empty() {
            return Ok(String::new());
        }

        let filename = format!(
            "{}_shard_{:06}.sfraw",
            self.prefix, self.current_shard_idx
        );
        let path = Path::new(&self.output_dir).join(&filename);

        std::fs::create_dir_all(&self.output_dir)
            .map_err(|e| format!("Failed to create output dir: {}", e))?;

        let file = File::create(&path)
            .map_err(|e| format!("Failed to create {}: {}", path.display(), e))?;
        let mut writer = BufWriter::new(file);

        // Write header
        writer
            .write_all(SFRAW_MAGIC)
            .map_err(|e| format!("Write error: {}", e))?;
        writer
            .write_all(&SFRAW_VERSION.to_le_bytes())
            .map_err(|e| format!("Write error: {}", e))?;
        let n = self.buffer.len() as u32;
        writer
            .write_all(&n.to_le_bytes())
            .map_err(|e| format!("Write error: {}", e))?;

        // Write each position
        for record in &self.buffer {
            // value as f32 LE
            writer
                .write_all(&record.value.to_le_bytes())
                .map_err(|e| format!("Write error: {}", e))?;

            // fen_len as u8
            if record.fen.len() > 255 {
                return Err(format!("FEN too long: {} bytes", record.fen.len()));
            }
            writer
                .write_all(&[record.fen.len() as u8])
                .map_err(|e| format!("Write error: {}", e))?;

            // fen bytes
            writer
                .write_all(record.fen.as_bytes())
                .map_err(|e| format!("Write error: {}", e))?;

            // move_len as u8
            if record.move_uci.len() > 255 {
                return Err(format!("Move UCI too long: {} bytes", record.move_uci.len()));
            }
            writer
                .write_all(&[record.move_uci.len() as u8])
                .map_err(|e| format!("Write error: {}", e))?;

            // move_uci bytes
            writer
                .write_all(record.move_uci.as_bytes())
                .map_err(|e| format!("Write error: {}", e))?;

            // side as u8 (1=White, 0=Black)
            writer
                .write_all(&[if record.side_white { 1u8 } else { 0u8 }])
                .map_err(|e| format!("Write error: {}", e))?;
        }

        writer
            .flush()
            .map_err(|e| format!("Flush error: {}", e))?;

        let path_str = path.to_string_lossy().to_string();
        self.buffer.clear();
        self.current_shard_idx += 1;

        Ok(path_str)
    }

    pub fn buffered(&self) -> usize {
        self.buffer.len()
    }

    pub fn next_shard_idx(&self) -> u32 {
        self.current_shard_idx
    }
}
