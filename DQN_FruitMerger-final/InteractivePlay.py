"""
FruitMergerGUI: Simple GUI wrapper for fruit merging game.
Handles rendering, mouse interactions, and optional fast simulation.
"""

import cv2
from Game import GameCore

class FruitMergerGUI:
    """GUI wrapper for fruit merging game"""
    FPS = 60

    def __init__(self, fast_mode: bool = False, window_name: str = "fruit-merger"):
        self.gc = GameCore()
        self.fast_mode = fast_mode
        self.window_name = window_name

        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self.on_mouse)

    def on_tick(self):
        """Update game and render frame"""
        self.gc.update(1.0 / self.FPS)
        self.gc.draw(debug=True)
        cv2.imshow(self.window_name, self.gc.screen)

    def on_mouse(self, event, x, y, flags, param=None):
        """Handle mouse interactions"""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.gc.click((x, y))
            if self.fast_mode:
                self.gc.update_until_stable(self.FPS)
        elif event == cv2.EVENT_MOUSEMOVE:
            self.gc.move((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.gc.save_screen()

    def run(self):
        """Main loop for GUI"""
        while True:
            self.on_tick()

            key = cv2.waitKey(int(1000 / self.FPS))

            if key != -1:
                print(key)

            # Quit conditions
            if key == ord("q") or key == 27:
                break
            if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) <= 0:
                break

        cv2.destroyAllWindows()


if __name__ == "__main__":
    gui = FruitMergerGUI(fast_mode=False)
    gui.run()