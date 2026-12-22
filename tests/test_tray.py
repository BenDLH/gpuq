import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
from datetime import timedelta
from pathlib import Path

from gpuq.arbiters import ConfigError, load_config, tray_wanted
from gpuq.store import Store, utc_now
from gpuq import tray as tray_module
from gpuq.tray import (IDLE, PROBLEM, RUNNING, TIP_LENGTH, WELCOME, WELCOME_TITLE, Tray, View, ask_to_quit, icon_image,
                       view)


class HomeCase(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.home = Path(folder.name)
        self.store = Store(self.home)

    def add(self, label, **fields):
        return self.store.add(label=label, command=["python"], cwd=str(self.home), **fields)


class ViewTests(HomeCase):
    def test_nothing_queued(self):
        self.assertEqual(view(self.store, {}), View(IDLE, ("Nothing queued",)))
        self.assertEqual(view(self.store, {"card": None}).tip, "gpuq\nNothing queued")

    def test_a_running_job_and_the_line_behind_it(self):
        job = self.add("eval sweep", estimate_seconds=1200)
        self.add("second"), self.add("third")
        self.store.claim(job.id)
        shown = view(self.store, {}, now=utc_now() + timedelta(minutes=5, seconds=-5))
        self.assertEqual(shown, View(RUNNING, ("Running: eval sweep, ~15m left", "2 jobs waiting")))

    def test_why_the_first_job_waits(self):
        job = self.add("first")
        self.store.set_reason(job.id, "waiting for the card's memory to free")
        self.assertEqual(view(self.store, {}).lines,
                         ("1 job waiting", "Next: waiting for the card's memory to free"))

    def test_a_wrong_config_shows_as_a_problem(self):
        shown = view(self.store, {"card": {"tone": "error", "text": "gpuq's config is wrong", "detail": "x" * 300}})
        self.assertEqual(shown.look, PROBLEM)
        self.assertTrue(shown.lines[0].startswith("gpuq's config is wrong: xxx"))

    def test_long_labels_fit_what_windows_takes(self):
        job = self.add("label " * 60, estimate_seconds=60)
        self.add("next")
        self.store.claim(job.id)
        self.assertLessEqual(len(view(self.store, {}).tip), TIP_LENGTH)
        self.assertLess(len(WELCOME), 256)
        self.assertLess(len(WELCOME_TITLE), 64)


class IconTests(unittest.TestCase):
    def test_the_image_is_as_large_as_its_header_says(self):
        for look in (IDLE, RUNNING, PROBLEM):
            for size in (16, 20, 24, 32):
                image = icon_image(look, size)
                header = struct.unpack("<IiiHHIIiiII", image[:40])
                self.assertEqual(header[:5], (40, size, size * 2, 1, 32))
                self.assertEqual(len(image), 40 + header[6])


class ClickTests(HomeCase):
    # As Windows 11 sent them for real clicks: moves, buttons going down and up, and double clicks.
    MOVE, LEFT, DOUBLE, RIGHT = [0x200], [0x201, 0x202], [0x201, 0x202, 0x203, 0x202], [0x204, 0x205]

    def setUp(self):
        super().setUp()
        self.open_page = mock.Mock()
        self.tray = Tray(look=lambda: View(IDLE, ()), open_page=self.open_page, quit=mock.Mock(), home=self.home)
        self.tray._menu = mock.Mock()

    def send(self, *events):
        for event in events:
            self.tray._on_message(0, tray_module.WM_ICON, 1, event)

    def test_a_click_opens_the_queue(self):
        self.send(*self.MOVE, *self.LEFT, *self.MOVE)
        self.open_page.assert_called_once_with()
        self.tray._menu.assert_not_called()

    def test_a_double_click_opens_it_once(self):
        self.send(*self.DOUBLE)
        self.assertEqual(self.open_page.call_count, 1)
        self.send(*self.LEFT)
        self.assertEqual(self.open_page.call_count, 2)

    def test_a_right_click_opens_the_menu(self):
        self.send(*self.MOVE, *self.RIGHT)
        self.tray._menu.assert_called_once_with()
        self.open_page.assert_not_called()


class PageIconTests(unittest.TestCase):
    def test_the_page_has_the_same_icon_colours(self):
        page = (Path(tray_module.__file__).with_name("ui_page.html")).read_text(encoding="utf-8")
        colours = ", ".join(f'{look}: "#{bytes(tray_module.TILES[look]).hex()}"' for look in (IDLE, RUNNING, PROBLEM))
        self.assertIn(f"const ICON_COLOURS = {{{colours}}};", page)
        self.assertIn(f"#{bytes(tray_module.INK).hex()}", page)


class ConfigTests(HomeCase):
    def test_the_icon_is_shown_unless_the_config_says_no(self):
        config = self.home / "config.json"
        self.assertTrue(tray_wanted(self.home))
        config.write_text('{"tray": false}', encoding="utf-8")
        self.assertFalse(tray_wanted(self.home))
        config.write_text('{"tray": "no"}', encoding="utf-8")
        self.assertTrue(tray_wanted(self.home))
        with self.assertRaises(ConfigError):
            load_config(self.home)


@unittest.skipUnless(sys.platform == "win32", "only Windows is supported")
class WindowTests(HomeCase):
    def test_it_quits_when_asked_and_goes_when_stopped(self):
        # In a process of its own: ask_to_quit finds it by its pid.
        (self.home / "tray-welcomed").touch()
        code = ("import sys, threading; from pathlib import Path; from gpuq.tray import IDLE, Tray, View\n"
                "quitting = threading.Event()\n"
                "tray = Tray(look=lambda: View(IDLE, ('A test',)), open_page=print, quit=quitting.set,"
                " home=Path(sys.argv[1]))\n"
                "tray.start(); tray.ready.wait(20); import os; print(os.getpid(), flush=True)\n"
                "asked = quitting.wait(20); tray.stop(); print(asked, tray._thread.is_alive())")
        process = subprocess.Popen([sys.executable, "-c", code, str(self.home)], stdout=subprocess.PIPE, text=True,
                                   cwd=Path(__file__).parents[1])
        pid = int(process.stdout.readline())
        self.assertTrue(ask_to_quit(pid))
        out, _ = process.communicate(timeout=60)
        self.assertEqual(out.split(), ["True", "False"])
        self.assertFalse(ask_to_quit(pid))

    def test_it_is_drawn_again_when_the_screens_scaling_changes(self):
        (self.home / "tray-welcomed").touch()
        tray = Tray(look=lambda: View(IDLE, ("A test",)), open_page=print, quit=print, home=self.home)
        sizes, drawn, twice = [16, 32], [], threading.Event()
        tray._size = lambda: sizes.pop(0) if len(sizes) > 1 else sizes[0]
        make = tray._icon

        def icon(look, size):
            drawn.append(size)
            if len(drawn) == 2:
                twice.set()
            return make(look, size)

        tray._icon = icon
        tray.start()
        self.assertTrue(twice.wait(timeout=10))
        tray.stop()
        self.assertEqual(drawn, [16, 32])

    def test_a_look_that_fails_does_not_end_it(self):
        (self.home / "tray-welcomed").touch()
        looks = [RuntimeError("the queue is locked")]
        looked = threading.Event()

        def look():
            if looks:
                raise looks.pop()
            looked.set()
            return View(IDLE, ("A test",))

        tray = Tray(look=look, open_page=print, quit=print, home=self.home)
        with self.assertLogs("gpuq", level="ERROR"):
            tray.start()
            self.assertTrue(looked.wait(timeout=10))
        tray.stop()
        self.assertFalse(tray._thread.is_alive())


if __name__ == "__main__":
    unittest.main()
