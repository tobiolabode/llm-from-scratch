"""Try writing position_vector by hand, then run this file to check it."""

import math

import torch


def position_vector(position, width):
    row = []
    for column in range(0, width, 2):
        scale = 10_000 ** (column / width)
        angle = position / scale
        row.append(math.sin(angle))
        if column + 1 < width:
            row.append(math.cos(angle))
    return row

def manual_pos_vector(postion, width):
    """Manually compute the position vector for a given position and width."""
    row = []
    for column in range(0, width , 2):
        scale = 10_000 ** (column / width)
        angle = postion / scale
        row.append(math.sin(angle))
        if column + 1 < width:
            row.append(math.cos(angle))
    return row



if __name__ == "__main__":
    torch.set_printoptions(precision=6)
    # Pretend this is the row our token embedding learned for "a".
    tok_emb = torch.tensor([0.2, -0.1, 0.4, 0.3])

    for position, character in enumerate("aa"):
        pos_emb = torch.tensor(position_vector(position, len(tok_emb)))
        x = tok_emb + pos_emb
        print(f"{character!r} at position {position}")
        print("  token   ", tok_emb)
        print("  position", pos_emb)
        print("  sum     ", x)
