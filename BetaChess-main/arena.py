import os

import torch

from beta_chess import ChessNet, load_model_checkpoint
from evaluation import play_eval_game
from MCTS import load_settings
import book_starts

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(model_name):
    net = ChessNet()
    net.eval()
    net.to(DEVICE)

    model_path = f"model_data/{model_name}"
    if not os.path.exists(model_path):
        print(f"Model {model_path} not found")
        return None

    print(f"Loading model {model_path}")
    if not load_model_checkpoint(net, model_path, strict=True):
        return None
    return net


def _default_model_stats(model_name):
    return {
        "model_name": model_name,
        "wins": 0,
        "losses": 0,
        "draws": 0,
        "elo": 1000.0,
    }


def discover_model_files():
    if not os.path.exists("model_data"):
        return []
    return sorted(
        file for file in os.listdir("model_data") if file.endswith(".pth.tar")
    )


def init_model_stats():
    model_stats = {}

    if os.path.exists("model_stats.txt"):
        with open("model_stats.txt", "r") as f:
            for line in f.readlines():
                line = line.split("|")
                model_name = line[0].split(":")[1].strip()
                wins = int(line[1].split(":")[1].strip())
                losses = int(line[2].split(":")[1].strip())
                draws = int(line[3].split(":")[1].strip())
                elo = float(line[4].split(":")[1].strip())
                model_stats[model_name] = {
                    "model_name": model_name,
                    "wins": wins,
                    "losses": losses,
                    "draws": draws,
                    "elo": elo,
                }
        for file in discover_model_files():
            model_stats.setdefault(file, _default_model_stats(file))
        return model_stats

    for file in discover_model_files():
        model_stats[file] = _default_model_stats(file)

    return model_stats


def save_model_stats(model_stats):
    with open("model_stats.txt", "w") as f:
        for model_name, stats in model_stats.items():
            f.write(
                f"Name: {model_name} | Wins: {stats['wins']} | "
                f"Losses: {stats['losses']} | Draws: {stats['draws']} | "
                f"Elo: {stats['elo']}\n"
            )


def update_model_stats(model_stats, model_white, model_black, result):
    if result == "1-0":
        model_stats[model_white]["wins"] += 1
        model_stats[model_black]["losses"] += 1
        score_white = 1.0
    elif result == "0-1":
        model_stats[model_white]["losses"] += 1
        model_stats[model_black]["wins"] += 1
        score_white = 0.0
    else:
        model_stats[model_white]["draws"] += 1
        model_stats[model_black]["draws"] += 1
        score_white = 0.5

    elo_white = model_stats[model_white]["elo"]
    elo_black = model_stats[model_black]["elo"]
    expected_white = 1 / (1 + 10 ** ((elo_black - elo_white) / 400))
    expected_black = 1 / (1 + 10 ** ((elo_white - elo_black) / 400))

    model_stats[model_white]["elo"] = elo_white + 32 * (score_white - expected_white)
    model_stats[model_black]["elo"] = elo_black + 32 * (
        (1.0 - score_white) - expected_black
    )

    save_model_stats(model_stats)
    return model_stats


def compete(model_white, model_black, num_reads=256, max_fullmoves=120, iteration=0):
    start_board, _ = book_starts.sample_book_board(iteration)
    return play_eval_game(
        model_white,
        model_black,
        num_reads=num_reads,
        max_fullmoves=max_fullmoves,
        start_board=start_board,
        verbose=True,
    )


def arena():
    load_settings()
    model_stats = init_model_stats()
    model_names = list(model_stats.keys())

    game_counter = 0
    for i, white_model_name in enumerate(model_names):
        for j, black_model_name in enumerate(model_names):
            if i == j:
                continue

            print(f"Competing {white_model_name} (white) vs {black_model_name} (black)...")
            model_white = load_model(white_model_name)
            model_black = load_model(black_model_name)

            if model_white is None or model_black is None:
                continue

            result = compete(model_white, model_black, iteration=game_counter)
            game_counter += 1
            model_stats = update_model_stats(
                model_stats, white_model_name, black_model_name, result
            )


if __name__ == "__main__":
    arena()
