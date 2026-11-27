"""Function-shaped command helpers reachable through Atlas ``op=command``.

This package is a namespace of callable helpers, not a CLI and not a Python
process entry point. The sole command-line entry is the Rust ``atlas`` binary;
Python is invoked only as the NDJSON worker and dispatches named API functions.

Modules that still expose an argparse-style ``main(argv)`` are compatibility
items to migrate individually. New modules must expose typed function arguments
and must not add ``__main__`` or import a second dispatcher.
"""
