Q ?= --hd
# ------------------------------------------------------------ RoPE (ManimGL + manim-slides, ← / →)
#   make rope-manim                   render what changed, present fullscreen in the browser
#   make rope-manim L=L2              one lesson (any part of a scene name)
#   make rope-manim Q=-l              fast 480p while editing (default: auto = sized to the main screen)
#   make rope-manim-html              same slides in the browser (T = contents sidebar)
.PHONY: rope-manim rope-manim-qt rope-manim-html rope-manim-install rope-manim-render rope-manim-test rope-manim-clean
ROPE_MANIM_DIR := yt-videos/video-1/rope-manim
ROPE_MANIM_ARGS = $(L) --quality=$(if $(filter command line environment,$(origin Q)),$(Q),auto)

rope-manim-install:
	cd $(ROPE_MANIM_DIR) && uv sync

rope-manim-render:
	cd $(ROPE_MANIM_DIR) && uv run python render.py $(ROPE_MANIM_ARGS)

rope-manim:
	cd $(ROPE_MANIM_DIR) && uv run python render.py $(ROPE_MANIM_ARGS) --present

rope-manim-qt:
	cd $(ROPE_MANIM_DIR) && uv run python render.py $(ROPE_MANIM_ARGS) --present --qt

rope-manim-html:
	cd $(ROPE_MANIM_DIR) && uv run python render.py $(ROPE_MANIM_ARGS) --html

rope-manim-test:
	cd $(ROPE_MANIM_DIR) && uv run pytest -q

rope-manim-clean:
	rm -rf $(ROPE_MANIM_DIR)/slides $(ROPE_MANIM_DIR)/media $(ROPE_MANIM_DIR)/videos
