// UCI engine lifecycle and communication with Fairy-Stockfish.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub struct UCIEngine {
    process: Child,
    reader: BufReader<std::process::ChildStdout>,
    writer: std::process::ChildStdin,
}

impl UCIEngine {
    /// Spawn a Fairy-Stockfish process and initialize it for Antichess.
    pub fn new(engine_path: &str, threads: u32, hash_mb: u32) -> Result<Self, String> {
        let mut process = Command::new(engine_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed to spawn engine '{}': {}", engine_path, e))?;

        let reader = BufReader::new(process.stdout.take().unwrap());
        let writer = process.stdin.take().unwrap();

        let mut engine = UCIEngine {
            process,
            reader,
            writer,
        };

        // UCI handshake
        engine.send("uci")?;
        engine.read_until("uciok", Duration::from_secs(15))?;

        // Set variant to giveaway (Antichess)
        engine.send("setoption name UCI_Variant value giveaway")?;
        engine.send("isready")?;
        engine.read_until("readyok", Duration::from_secs(15))?;

        // Configure threads and hash
        engine.send(&format!("setoption name Threads value {}", threads))?;
        engine.send(&format!("setoption name Hash value {}", hash_mb))?;
        engine.send("isready")?;
        engine.read_until("readyok", Duration::from_secs(15))?;

        Ok(engine)
    }

    /// Send a command to the engine.
    pub fn send(&mut self, cmd: &str) -> Result<(), String> {
        writeln!(self.writer, "{}", cmd)
            .map_err(|e| format!("Failed to send command '{}': {}", cmd, e))?;
        self.writer
            .flush()
            .map_err(|e| format!("Failed to flush after '{}': {}", cmd, e))
    }

    /// Read engine output until a line containing the keyword appears.
    pub fn read_until(&mut self, keyword: &str, timeout: Duration) -> Result<Vec<String>, String> {
        let start = Instant::now();
        let mut lines = Vec::new();

        loop {
            if start.elapsed() > timeout {
                return Err(format!(
                    "Timed out waiting for '{}' after {:.1}s",
                    keyword,
                    timeout.as_secs_f32()
                ));
            }

            let mut line = String::new();
            match self.reader.read_line(&mut line) {
                Ok(0) => {
                    // EOF
                    return Err(format!(
                        "Engine closed stdout while waiting for '{}'",
                        keyword
                    ));
                }
                Ok(_) => {
                    let trimmed = line.trim().to_string();
                    if trimmed.contains(keyword) {
                        lines.push(trimmed);
                        return Ok(lines);
                    }
                    lines.push(trimmed);
                }
                Err(e) => {
                    return Err(format!("Read error while waiting for '{}': {}", keyword, e));
                }
            }
        }
    }

    /// Send "position fen ..." to set up the given position.
    pub fn set_position_fen(&mut self, fen: &str) -> Result<(), String> {
        self.send(&format!("position fen {}", fen))
    }

    /// Send "go depth N" and return the bestmove.
    pub fn go_depth(&mut self, depth: u32) -> Result<Option<String>, String> {
        self.send(&format!("go depth {}", depth))?;
        let output = self.read_until("bestmove", Duration::from_secs(120))?;

        for line in &output {
            if line.starts_with("bestmove") {
                let parts: Vec<&str> = line.split_whitespace().collect();
                if parts.len() >= 2 {
                    let best = parts[1];
                    if best == "(none)" {
                        return Ok(None);
                    }
                    return Ok(Some(best.to_string()));
                }
            }
        }

        Err("No bestmove found in engine output".into())
    }

    /// Send "ucinewgame" to reset engine state for a new game.
    pub fn ucinewgame(&mut self) -> Result<(), String> {
        self.send("ucinewgame")?;
        self.send("isready")?;
        self.read_until("readyok", Duration::from_secs(15))?;
        Ok(())
    }

    /// Shut down the engine gracefully.
    pub fn quit(&mut self) -> Result<(), String> {
        let _ = self.send("quit");

        // Wait up to 10 seconds for the process to exit
        let start = Instant::now();
        loop {
            match self.process.try_wait() {
                Ok(Some(_status)) => return Ok(()),
                Ok(None) => {
                    if start.elapsed() > Duration::from_secs(10) {
                        let _ = self.process.kill();
                        let _ = self.process.wait();
                        return Ok(());
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                Err(e) => {
                    let _ = self.process.kill();
                    let _ = self.process.wait();
                    return Err(format!("Error waiting for engine quit: {}", e));
                }
            }
        }
    }

    /// Check if the engine process is still alive.
    pub fn is_alive(&mut self) -> bool {
        match self.process.try_wait() {
            Ok(None) => true,  // Still running
            Ok(Some(_)) => false, // Exited
            Err(_) => false,
        }
    }
}

impl Drop for UCIEngine {
    fn drop(&mut self) {
        let _ = self.quit();
    }
}
