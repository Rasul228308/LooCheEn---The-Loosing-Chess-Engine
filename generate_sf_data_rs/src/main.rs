// Main entry point: CLI parsing, orchestration, and signal handling.
//
// Spawns N Fairy-Stockfish engine processes in parallel threads,
// each generating Antichess self-play games at the configured depth.
// Positions are saved as .sfraw binary shards, with periodic checkpoints.
//
// Usage:
//   generate_sfraw --engine-path engines/fairy-stockfish.exe --depth 20 --output-dir datasets/stockfish_depth20/
//   generate_sfraw --engine-path engines/fairy-stockfish.exe --depth 20 --num-games 10000 --num-workers 4

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;

mod board;
mod checkpoint;
mod encoding;
mod engine;
mod worker;
mod writer;

use clap::Parser;
use worker::{run_worker, WorkerConfig};

#[derive(Parser, Debug)]
#[command(name = "generate_sfraw")]
#[command(about = "High-speed Antichess game generator using Fairy-Stockfish", long_about = None)]
struct Args {
    /// Path to Fairy-Stockfish binary
    #[arg(long, default_value = "engines/fairy-stockfish.exe")]
    engine_path: String,

    /// Search depth per move
    #[arg(long, default_value = "20")]
    depth: u32,

    /// Total games to generate (0 = infinite, until Ctrl+C)
    #[arg(long, default_value = "0")]
    num_games: u64,

    /// Number of parallel engine instances (worker threads)
    #[arg(long, default_value = "4")]
    num_workers: u32,

    /// Threads per engine (UCI Threads option)
    #[arg(long, default_value = "4")]
    engine_threads: u32,

    /// Hash table size per engine in MB
    #[arg(long, default_value = "128")]
    engine_hash_mb: u32,

    /// Output directory for .sfraw shards
    #[arg(long, default_value = "datasets/stockfish_depth20")]
    output_dir: String,

    /// Positions per .sfraw shard
    #[arg(long, default_value = "1024")]
    positions_per_shard: usize,

    /// Maximum plies per game (fullmoves * 2)
    #[arg(long, default_value = "160")]
    game_limit: u32,

    /// Games between checkpoint saves per worker
    #[arg(long, default_value = "100")]
    checkpoint_interval: u64,
}

fn main() {
    let args = Args::parse();

    // Validate engine path
    if !Path::new(&args.engine_path).exists() {
        eprintln!(
            "ERROR: Engine not found: '{}'",
            args.engine_path
        );
        eprintln!(
            "Download Fairy-Stockfish from: https://github.com/ianfab/Fairy-Stockfish/releases"
        );
        std::process::exit(1);
    }

    // Create output directory
    if let Err(e) = std::fs::create_dir_all(&args.output_dir) {
        eprintln!("ERROR: Failed to create output dir '{}': {}", args.output_dir, e);
        std::process::exit(1);
    }

    // Distribute games across workers
    let games_per_worker = if args.num_games == 0 {
        0 // infinite
    } else {
        args.num_games / args.num_workers as u64
    };
    let remainder = if args.num_games == 0 {
        0
    } else {
        args.num_games % args.num_workers as u64
    };

    // Shared running flag for graceful shutdown
    let running = Arc::new(AtomicBool::new(true));
    let running_clone = running.clone();

    // Set up Ctrl+C handler
    ctrlc::set_handler(move || {
        eprintln!("\nReceived interrupt signal. Shutting down gracefully...");
        running_clone.store(false, Ordering::SeqCst);
        // On second Ctrl+C, force exit
        static EMERGENCY: AtomicBool = AtomicBool::new(false);
        if EMERGENCY.swap(true, Ordering::SeqCst) {
            eprintln!("Forcing exit!");
            std::process::exit(1);
        }
    })
    .expect("Failed to set Ctrl+C handler");

    println!(
        "=== BetaChess Stockfish Game Generator ==="
    );
    println!(
        "Engine:       {}",
        args.engine_path
    );
    println!("Depth:        {}", args.depth);
    println!(
        "Workers:      {} ({} threads each, {} MB hash)",
        args.num_workers, args.engine_threads, args.engine_hash_mb
    );
    println!(
        "Total games:  {}",
        if args.num_games == 0 {
            "infinite (until Ctrl+C)".to_string()
        } else {
            args.num_games.to_string()
        }
    );
    println!("Output:       {}/", args.output_dir);
    println!("Pos/shard:    {}", args.positions_per_shard);
    println!("Game limit:   {} plies", args.game_limit);
    println!("Checkpoint:   every {} games", args.checkpoint_interval);
    println!();

    // Spawn worker threads
    let mut handles = Vec::new();

    for w in 0..args.num_workers {
        let engine_path = args.engine_path.clone();
        let output_dir = args.output_dir.clone();
        let running = running.clone();

        let mut num_g = games_per_worker;
        if w < remainder as u32 {
            num_g += 1;
        }

        // Per-worker prefix: includes worker ID to avoid shard collisions
        let prefix = format!("sf_depth{}_w{}", args.depth, w);

        let cfg = WorkerConfig {
            worker_id: w,
            engine_path,
            depth: args.depth,
            num_games: num_g,
            game_limit: args.game_limit,
            output_dir,
            prefix,
            positions_per_shard: args.positions_per_shard,
            start_shard_idx: 0, // checkpoint will override on resume
            engine_threads: args.engine_threads,
            engine_hash_mb: args.engine_hash_mb,
            checkpoint_interval: args.checkpoint_interval,
        };

        let handle = thread::spawn(move || {
            run_worker(cfg, running);
        });
        handles.push(handle);
    }

    // Wait for all workers to complete
    for handle in handles {
        let _ = handle.join();
    }

    println!("\n=== All workers finished ===");
    println!("Output saved to: {}/", args.output_dir);
    println!(
        "Convert to NPZ with: python convert_sfraw_to_npz.py --input-dir {} --output-dir <npz_dir>",
        args.output_dir
    );
}
