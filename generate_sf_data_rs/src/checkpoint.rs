// Worker checkpoint save/load for crash-resume support.

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct WorkerCheckpoint {
    pub worker_id: u32,
    pub game_num: u64,
    pub shard_idx: u32,
    pub total_positions: u64,
    pub white_wins: u64,
    pub black_wins: u64,
    pub draws: u64,
}

impl WorkerCheckpoint {
    pub fn new(worker_id: u32) -> Self {
        WorkerCheckpoint {
            worker_id,
            game_num: 0,
            shard_idx: 0,
            total_positions: 0,
            white_wins: 0,
            black_wins: 0,
            draws: 0,
        }
    }

    /// Filename pattern for checkpoint files.
    pub fn filename(&self, output_dir: &str, prefix: &str) -> String {
        Path::new(output_dir)
            .join(format!("_sf_worker_{}_{}_ckpt.json", self.worker_id, prefix))
            .to_string_lossy()
            .to_string()
    }

    /// Save checkpoint to disk.
    pub fn save(&self, output_dir: &str, prefix: &str) -> Result<(), String> {
        let path = self.filename(output_dir, prefix);
        let json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Serialize error: {}", e))?;
        std::fs::write(&path, json)
            .map_err(|e| format!("Failed to write checkpoint {}: {}", path, e))
    }

    /// Load checkpoint from disk, if it exists.
    pub fn load(worker_id: u32, output_dir: &str, prefix: &str) -> Option<Self> {
        let path = Path::new(output_dir)
            .join(format!("_sf_worker_{}_{}_ckpt.json", worker_id, prefix));
        if path.exists() {
            match std::fs::read_to_string(&path) {
                Ok(json) => {
                    match serde_json::from_str::<WorkerCheckpoint>(&json) {
                        Ok(ckpt) => Some(ckpt),
                        Err(e) => {
                            eprintln!(
                                "Warning: corrupted checkpoint {}: {}. Starting fresh.",
                                path.display(),
                                e
                            );
                            None
                        }
                    }
                }
                Err(e) => {
                    eprintln!(
                        "Warning: failed to read checkpoint {}: {}. Starting fresh.",
                        path.display(),
                        e
                    );
                    None
                }
            }
        } else {
            None
        }
    }

    /// Delete the checkpoint file.
    pub fn delete(&self, output_dir: &str, prefix: &str) {
        let path = self.filename(output_dir, prefix);
        let _ = std::fs::remove_file(&path);
    }
}
