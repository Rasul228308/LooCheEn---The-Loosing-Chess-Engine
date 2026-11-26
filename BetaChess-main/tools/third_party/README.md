# Fairy-Stockfish 14 (third-party binary)

Downloaded 2026-11-26 for the absolute antichess ladder (S4). Inference only;
not used for training, promotion, or the production pointer.

- Official release page: https://github.com/fairy-stockfish/Fairy-Stockfish/releases/tag/fairy_sf_14
- Asset URL: https://github.com/fairy-stockfish/Fairy-Stockfish/releases/download/fairy_sf_14/fairy-stockfish_x86-64
- Local path: `tools/third_party/fairy-stockfish_x86-64`
- Size: 2,337,696 bytes
- SHA256: `ab6b85823152e78654092dc2fbb154956a559c6ef0455d728268544390ee150f`
- Licence: GPLv3 (per the official release page and repository)
- Download command: `nice -n 10 curl -fL --retry 2 -o ... <asset URL>`

Verification on this machine:

```text
$ tools/third_party/fairy-stockfish_x86-64
uci
id name Fairy-Stockfish 14
id author Fabian Fichter
...
uciok
setoption name UCI_Variant value antichess
isready
readyok
position startpos
go nodes 1
bestmove a2a3
```

No system install, no files outside `tools/third_party/`. The binary is a
dynamically linked x86-64 ELF and uses the host's standard glibc.
