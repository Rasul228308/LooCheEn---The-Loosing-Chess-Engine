import io

import chess
import chess.pgn
import chess.variant

pgn_text = """[Event "Fairy-Stockfish Antichess Self-Play"]
[Site "BetaChess"]
[Date "2026.07.01"]
[Round "-"]
[White "Fairy-Stockfish (depth 12)"]
[Black "Fairy-Stockfish (depth 12)"]
[Result "0-1"]
[Variant "Antichess"]
[Depth "12"]
[PlyCount "89"]

1. d2d3 d7d6 2. g2g4 c8g4 3. c1h6 g7h6 4. b1d2 g4e2 5. e1e2 h6h5 6. e2f3 h5h4 7. f3g3 h4g3 8. f2g3 e7e5 9. d3d4 e5d4 10. f1a6 b8a6 11. b2b3 d8h4 12. g3h4 a6b4 13. a1b1 b4c2 14. d1c2 g8h6 15. c2c7 f8g7 16. c7b7 a8d8 17. b7f7 e8f7 18. b1b2 f7f6 19. d2f1 h8g8 20. h4h5 d4d3 21. b2f2 g7f8 22. f2f6 g8g1 23. h1g1 h6g8 24. f6f8 d8f8 25. g1g8 f8f1 26. g8g4 f1c1 27. h2h4 d3d2 28. g4g6 h7g6 29. h5g6 d2d1r 30. b3b4 d6d5 31. b4b5 d1g1 32. h4h5 g1g6 33. h5g6 a7a6 34. b5a6 d5d4 35. g6g7 d4d3 36. a6a7 d3d2 37. a7a8k c1b1 38. g7g8n d2d1r 39. a2a4 d1c1 40. a8b8 b1b8 41. a4a5 b8g8 42. a5a6 g8b8 43. a6a7 c1c4 44. a7b8k c4c8 45. b8c8 0-1"""

game = chess.pgn.read_game(io.StringIO(pgn_text))
board = chess.variant.AntichessBoard()
move_count = 0
for move in game.mainline_moves():
    assert move in board.legal_moves, f"Illegal move {move} at ply {move_count}"
    board.push(move)
    move_count += 1

print(f"PGN valid: {move_count} legal moves played")
print(f"Final FEN: {board.fen()}")
print(f"Result: {board.result()}")

pm = board.piece_map()
white_pieces = [p.symbol() for sq, p in pm.items() if p.color == chess.WHITE]
black_pieces = [p.symbol() for sq, p in pm.items() if p.color == chess.BLACK]
print(f"White remaining ({len(white_pieces)}): {white_pieces}")
print(f"Black remaining ({len(black_pieces)}): {black_pieces}")
