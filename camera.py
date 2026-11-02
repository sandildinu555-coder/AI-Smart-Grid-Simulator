import pygame


class Camera:
    def __init__(self, viewport, world_width, world_height):
        self.viewport = viewport.copy()

        self.world_width = world_width
        self.world_height = world_height

        # The minimum zoom shows the entire map.
        self.min_zoom = min(
            viewport.width / world_width,
            viewport.height / world_height,
        )
        self.max_zoom = 2.5

        self.zoom = self.min_zoom
        self.x = 0.0
        self.y = 0.0

        self.fit_map()

    def fit_map(self):
        """Zoom out to show the entire world."""
        self.zoom = self.min_zoom
        self.x = 0.0
        self.y = 0.0
        self._clamp_position()

    def screen_to_world(self, position):
        """Convert a window position into a map position."""
        screen_x, screen_y = position

        world_x = (
            self.x
            + (screen_x - self.viewport.x) / self.zoom
        )
        world_y = (
            self.y
            + (screen_y - self.viewport.y) / self.zoom
        )

        return world_x, world_y

    def world_to_screen(self, position):
        """Convert a map position into a window position."""
        world_x, world_y = position

        screen_x = (
            self.viewport.x
            + (world_x - self.x) * self.zoom
        )
        screen_y = (
            self.viewport.y
            + (world_y - self.y) * self.zoom
        )

        return round(screen_x), round(screen_y)

    def world_rectangle(self, rectangle):
        """Convert a map rectangle into a screen rectangle."""
        x, y, width, height = rectangle

        screen_x, screen_y = self.world_to_screen((x, y))

        return pygame.Rect(
            screen_x,
            screen_y,
            max(1, round(width * self.zoom)),
            max(1, round(height * self.zoom)),
        )

    def pan(self, movement):
        """Move the map with the dragged mouse."""
        dx, dy = movement

        self.x -= dx / self.zoom
        self.y -= dy / self.zoom

        self._clamp_position()

    def zoom_at(self, factor, screen_position):
        """Zoom around the point under the mouse."""
        world_x, world_y = self.screen_to_world(
            screen_position
        )

        self.zoom = max(
            self.min_zoom,
            min(self.max_zoom, self.zoom * factor),
        )

        local_x = screen_position[0] - self.viewport.x
        local_y = screen_position[1] - self.viewport.y

        self.x = world_x - local_x / self.zoom
        self.y = world_y - local_y / self.zoom

        self._clamp_position()

    def _clamp_position(self):
        """Keep the camera within the map boundaries."""
        visible_width = self.viewport.width / self.zoom
        visible_height = self.viewport.height / self.zoom

        if visible_width >= self.world_width:
            self.x = (
                self.world_width - visible_width
            ) / 2
        else:
            self.x = max(
                0.0,
                min(
                    self.x,
                    self.world_width - visible_width,
                ),
            )

        if visible_height >= self.world_height:
            self.y = (
                self.world_height - visible_height
            ) / 2
        else:
            self.y = max(
                0.0,
                min(
                    self.y,
                    self.world_height - visible_height,
                ),
            )