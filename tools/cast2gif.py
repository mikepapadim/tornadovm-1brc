"""Draws an asciinema recording as a GIF: python3 cast2gif.py in.cast out.gif [longest pause in s]"""
import json, re, sys
from PIL import Image, ImageDraw, ImageFont

lines = open(sys.argv[1], encoding="utf-8").read().splitlines()
head, events = json.loads(lines[0]), [json.loads(l) for l in lines[1:]]
longest = float(sys.argv[3]) if len(sys.argv) > 3 else 1.5
cols, rows, size, pad = head["width"], head["height"], 18, 16
fonts = [ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSansMono{b}.ttf", size) for b in ("", "-Bold")]
cw, ch = fonts[0].getsize("M")[0], size + 7
COLOURS = {"32": (80, 220, 120), "2": (130, 138, 150)}
screen, row, col, style = [[] for _ in range(rows)], 0, 0, set()
frames, times = [], []

def draw():
    image = Image.new("RGB", (cols * cw + 2 * pad, rows * ch + 2 * pad), (16, 20, 28))
    d = ImageDraw.Draw(image)
    for y, line in enumerate(screen):
        for x, (c, s) in enumerate(line):
            colour = next((COLOURS[k] for k in ("2", "32") if k in s), (228, 232, 240))
            d.text((pad + x * cw, pad + y * ch), c, fill=colour, font=fonts["1" in s and "2" not in s])
    return image.quantize(32)

for _, kind, text in (e for e in events if e[1] == "o"):
    for part in re.findall(r"\x1b\[[0-9;?]*[a-zA-Z]|.|\n|\r", text):
        if part.startswith("\x1b["):
            if part.endswith("m"):
                for code in part[2:-1].split(";"):
                    style = set() if code in ("", "0") else style | {code}
        elif part == "\n":
            row += 1
            if row == rows:
                screen.pop(0); screen.append([]); row -= 1
        elif part == "\r":
            col = 0
        else:
            line = screen[row]
            line.extend([(" ", set())] * (col + 1 - len(line)))
            line[col] = (part, set(style)); col += 1
    frames.append(draw()); times.append(_)
ends = times[1:] + [times[-1] + 4]
durations = [int(max(0.03, min(longest, b - a) if i < len(times) - 1 else 4) * 1000) for i, (a, b) in enumerate(zip(times, ends))]
frames[0].save(sys.argv[2], save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
print(len(frames), "frames", sum(durations) / 1000, "s")
