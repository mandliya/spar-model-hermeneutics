# Talk and poster source (copy)

A copy of the source of the Demo Day talk and poster, taken on 10 Dec 2026 from the site repo
`ggrazianoknapp/spar-demo-day-talk` at commit 0fe8775 (live at ggrazianoknapp.github.io/spar-demo-day-talk, poster at
/poster/). The site repo stays the one that is published; this copy keeps the code next to the data it is built from.

- `template.html`: the slides; `poster_template.html`: the poster.
- `build.py`: inlines `talk_data.json` and `report_data.json` into `index.html` and `poster/index.html`.
- `talk_data.json` / `report_data.json`: the numbers the slides and poster show, made by `../talk_poster_data.py`
  from the phase 2 result files (and TQ's white-box chart data).

To rebuild: copy these files into a checkout of the site repo and run `python3 build.py` there.
