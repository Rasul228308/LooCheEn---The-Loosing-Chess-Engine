// Per-thread game generation loop.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::board::{AntichessBoard, Color, UCIMove};
use crate::checkpoint::WorkerCheckpoint;
use crate::engine::UCIEngine;
use crate::writer::{PositionRecord, ShardWriter};

pub struct WorkerConfig {
    pub worker_id: u32,
    pub engine_path: String,
    pub depth: u32,
    pub num_games: u64,
    pub game_limit: u32,
    pub output_dir: String,
    pub prefix: String,
    pub positions_per_shard: usize,
    pub start_shard_idx: u32,
    pub engine_threads: u32,
    pub engine_hash_mb: u32,
    pub checkpoint_interval: u64,
}

pub fn run_worker(cfg: WorkerConfig, running: Arc<AtomicBool>) {
    let mut ckpt = WorkerCheckpoint::load(cfg.worker_id, &cfg.output_dir, &cfg.prefix)
        .unwrap_or_else(|| WorkerCheckpoint::new(cfg.worker_id));

    if ckpt.shard_idx == 0 && cfg.start_shard_idx > 0 {
        ckpt.shard_idx = cfg.start_shard_idx;
    }

    let mut writer = ShardWriter::new(
        &cfg.output_dir,
        &cfg.prefix,
        cfg.positions_per_shard,
        ckpt.shard_idx,
    );

    println!(
        "[Worker {}] depth={}, engine_threads={}, hash={}MB. Resume from game {}",
        cfg.worker_id, cfg.depth, cfg.engine_threads, cfg.engine_hash_mb, ckpt.game_num
    );

    let mut engine: Option<UCIEngine> = None;
    let mut consecutive_crashes = 0u32;

    let max_game = if cfg.num_games == 0 { u64::MAX } else { cfg.num_games };
    let mut game_num = ckpt.game_num;

    while game_num < max_game && running.load(Ordering::Relaxed) {
        if engine.is_none() {
            match UCIEngine::new(&cfg.engine_path, cfg.engine_threads, cfg.engine_hash_mb) {
                Ok(eng) => { engine = Some(eng); consecutive_crashes = 0; }
                Err(e) => {
                    eprintln!("[Worker {}] Engine start failed: {}", cfg.worker_id, e);
                    if !running.load(Ordering::Relaxed) { break; }
                    std::thread::sleep(Duration::from_secs(5));
                    consecutive_crashes += 1;
                    if consecutive_crashes >= 3 {
                        eprintln!("[Worker {}] Engine failed 3 times. Exiting.", cfg.worker_id);
                        break;
                    }
                    continue;
                }
            }
        }

        match generate_one_game(&cfg, &mut writer, engine.as_mut().unwrap(), game_num) {
            Ok(result) => {
                match result {
                    GameResult::WhiteWin => ckpt.white_wins += 1,
                    GameResult::BlackWin => ckpt.black_wins += 1,
                    GameResult::Draw => ckpt.draws += 1,
                }
                game_num += 1;
                ckpt.game_num = game_num;
                ckpt.shard_idx = writer.next_shard_idx();

                if game_num % cfg.checkpoint_interval == 0 {
                    let _ = ckpt.save(&cfg.output_dir, &cfg.prefix);
                }

                if game_num % 10 == 0 {
                    println!(
                        "[Worker {}] games={} shard={} W={} B={} D={}",
                        cfg.worker_id, game_num, writer.next_shard_idx(),
                        ckpt.white_wins, ckpt.black_wins, ckpt.draws
                    );
                }
            }
            Err(err) => {
                eprintln!("[Worker {}] Game {} error: {}. Restarting engine.", cfg.worker_id, game_num, err);
                if let Some(ref mut eng) = engine { let _ = eng.quit(); }
                engine = None;
                consecutive_crashes += 1;
                if consecutive_crashes >= 3 {
                    eprintln!("[Worker {}] Too many crashes. Exiting.", cfg.worker_id);
                    break;
                }
            }
        }
    }

    if writer.buffered() > 0 {
        if let Ok(path) = writer.flush_current() {
            if !path.is_empty() {
                println!("[Worker {}] Final shard: {}", cfg.worker_id, path);
            }
        }
    }

    ckpt.shard_idx = writer.next_shard_idx();
    let _ = ckpt.save(&cfg.output_dir, &cfg.prefix);

    if let Some(ref mut eng) = engine {
        let _ = eng.quit();
    }

    println!(
        "[Worker {}] Done. {} games. W={} B={} D={}",
        cfg.worker_id, game_num, ckpt.white_wins, ckpt.black_wins, ckpt.draws
    );
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GameResult {
    WhiteWin,
    BlackWin,
    Draw,
}

impl GameResult {
    fn to_value(self) -> f32 {
        match self {
            GameResult::WhiteWin => 1.0,
            GameResult::BlackWin => -1.0,
            GameResult::Draw => 0.0,
        }
    }

    fn value_for_side(self, side_white: bool) -> f32 {
        if side_white { self.to_value() } else { -self.to_value() }
    }
}

fn generate_one_game(
    cfg: &WorkerConfig,
    writer: &mut ShardWriter,
    engine: &mut UCIEngine,
    _game_num: u64,
) -> Result<GameResult, String> {
    let mut board = AntichessBoard::new();
    let mut positions: Vec<PositionRecord> = Vec::with_capacity(80);

    engine.ucinewgame()?;

    loop {
        if board.is_game_over() {
            break;
        }
        if board.fullmove_number > cfg.game_limit {
            // Game limit -> draw
            let result = GameResult::Draw;
            for pos in &mut positions {
                pos.value = result.value_for_side(pos.side_white);
            }
            for pos in positions {
                writer.push(pos).map_err(|e| format!("Write error: {}", e))?;
            }
            return Ok(GameResult::Draw);
        }

        let fen = board.to_fen();
        engine.set_position_fen(&fen)?;

        let bestmove = match engine.go_depth(cfg.depth)? {
            Some(m) => m,
            None => break, // game over
        };

        // Validate UCI parse
        let uci_move = UCIMove::from_uci(&bestmove).map_err(|e| {
            format!("Invalid UCI '{}': {}", bestmove, e)
        })?;

        // Record position BEFORE applying move
        positions.push(PositionRecord {
            value: 0.0, // filled after game ends
            fen: fen.clone(),
            move_uci: bestmove.clone(),
            side_white: board.turn == Color::White,
        });

        // Apply move
        board.push_uci_move(&uci_move).map_err(|e| {
            format!("Failed to apply {} to board (FEN: {}): {}", bestmove, fen, e)
        })?;
    }

    // Game over
    let result = match board.result() {
        1 => GameResult::WhiteWin,
        -1 => GameResult::BlackWin,
        _ => GameResult::Draw,
    };

    for pos in &mut positions {
        pos.value = result.value_for_side(pos.side_white);
    }
    for pos in positions {
        writer.push(pos).map_err(|e| format!("Write error: {}", e))?;
    }

    Ok(result)
}
