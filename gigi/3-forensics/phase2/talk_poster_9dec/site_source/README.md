# Can an open model stand in for a closed one?

Slides for the SPAR Fall 2026 Demo Day lightning talk (5 minutes, 19 December 2026).
Giuseppe Graziano and Tianqin Meng, mentored by John Yan and Yuqi Sun.

**Present it:** https://ggrazianoknapp.github.io/spar-demo-day-talk/

**Poster:** [download the PNG](https://ggrazianoknapp.github.io/spar-demo-day-talk/poster/poster.png) · [PDF](https://ggrazianoknapp.github.io/spar-demo-day-talk/poster/poster.pdf)

[![The poster](poster/poster.png)](https://ggrazianoknapp.github.io/spar-demo-day-talk/poster/poster.png)

- Arrow keys, space or a clicker to move; `F` for full screen; `N` for speaker notes.
- Slides 1-10 are the talk (black-box half, then white-box half); slides 11-18 are backup for questions.
- `slides.pdf` is the same deck as a PDF, in case the internet fails on the day.

**Poster:** https://ggrazianoknapp.github.io/spar-demo-day-talk/poster/ (1920×1080, one page). `poster/poster.png` (3840×2160) and
`poster/poster.pdf` are the files to submit; it reads the same data as the slides.

The numbers match the final report (9 December 2026). The black-box slides read `report_data.json`, made by
`gigi/3-forensics/phase2/talk_poster_9dec/talk_poster_data.py` in
[yanjo115/hermeneutics-spar2026](https://github.com/yanjo115/hermeneutics-spar2026): three authors (DeepSeek V4 Pro,
GPT-OSS-120B, GLM-5.3) distilled into Qwen3.6-27B, tested on 6 held-out tasks plus a control, and the earlier round's
reasoning comparison on the three tasks held out in both rounds. White-box numbers are the ones printed on Tianqin's
charts in `tianq/experiments/internal_readout_gap/report/`. To rebuild after new results:

```
cp <repo>/gigi/3-forensics/phase2/talk_poster_9dec/talk_poster_data.json report_data.json
python3 build.py        # refreshes index.html and poster/index.html
```

Edit `template.html` and `poster_template.html`, never the generated `index.html` files. After a rebuild, re-export the
poster PNG and PDF with headless Chrome (`--force-device-scale-factor=2 --screenshot`, `--print-to-pdf --no-pdf-header-footer`). The 4 December version of `slides.pdf` is in `archive/`.
