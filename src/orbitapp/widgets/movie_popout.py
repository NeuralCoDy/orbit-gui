"""Opens a stack or movie in its own viewer window. Used by StagePanel's Play Movie
buttons, ImageSlideshow's View Large and LoadTab.
"""

from __future__ import annotations

import numpy as np
from movieslider.gui.movie_slider_widget import MovieSliderWidget


def show_movie_popout(player: MovieSliderWidget | None, data: np.ndarray, title: str) -> MovieSliderWidget:
    """Shows ``data`` in ``player`` (a new MovieSliderWidget if None), titled ``title``,
    and brings it to the front. Returns the player so the caller can reuse it next time."""
    if player is None:
        player = MovieSliderWidget()
    player.show_movie(data)
    player.setWindowTitle(title)
    player.show()
    player.raise_()
    player.activateWindow()
    return player
