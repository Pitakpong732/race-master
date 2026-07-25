"""Qt overlay rendering.

Imports PySide6 at module scope, so this package is only imported from the CLI once
a graphical mode has been selected. Tests and headless analysis must never reach it.
"""
