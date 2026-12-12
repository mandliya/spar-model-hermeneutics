# SUPERSEDED 12 Dec v2: fig7.png is now drawn by build_report_figures.py from TQ's handoff numbers (readable at doc size); kept as a record.
# Figure 7 of the final report = TQ's checkpoint curve for the gender-secret organism
# (tianq/experiments/internal_readout_gap/report/mo_checkpoint_curve_gender_secret_female.png, pushed by TQ 11 Dec),
# with two changes only: John's wording (target/substitute instead of author/reader) in the title and legend, and the
# small-print footer cut (the report caption carries it). The plotted panels are TQ's pixels, untouched.
# His result files are on the gated HF dataset, not in git, so the chart is relabelled rather than redrawn.
# Run: uv run -q --with pillow --with matplotlib python make_fig7.py
import os
from pathlib import Path
import matplotlib
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[3] / "tianq/experiments/internal_readout_gap/report/mo_checkpoint_curve_gender_secret_female.png"
OUT = HERE / "figures/fig7.png"
FONT = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data/fonts/ttf/DejaVuSans.ttf")

im = Image.open(SRC).convert("RGB")
BG = im.getpixel((5, 5))
INK = (17, 17, 17)
CROP_Y = 1062  # below the x-axis labels of the lower row, above "How to read this"

markers = im.crop((2630, 10, 2692, 106))  # TQ's three legend markers (dashed line, blue line + dot, orange dot)
d = ImageDraw.Draw(im)
d.rectangle((0, 0, 2180, 80), fill=BG)          # old title
d.rectangle((2540, 0, im.width, 110), fill=BG)  # old legend

# 12 Dec (Ayush and Shivam on the doc: title every figure with its claim): bold claim title + the old title as a subtitle
title = ImageFont.truetype(FONT.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"), 29)
d.text((43, 6), "Without reasoning, the probe and J-space monitor improve early in distillation;",
       font=title, fill=INK)
d.text((43, 42), "with reasoning, the untrained substitute already reads the organism about as well as it reads itself",
       font=title, fill=INK)

leg = ImageFont.truetype(FONT, 21)
mx = 2575
im.paste(markers, (mx, 10))
for y, label in [(15, "target: the organism reading itself"),
                 (45, "substitute, by distillation step"),
                 (76, "step 0: the untrained substitute")]:
    d.text((mx + 70, y), label, font=leg, fill=INK)

im.crop((0, 0, im.width, CROP_Y)).save(OUT)
print("wrote", OUT, im.width, CROP_Y)
