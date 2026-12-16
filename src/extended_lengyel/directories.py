"""Define relative paths, for finding data-files."""

from pathlib import Path

module_directory = Path(__file__).parent
# Repository root in a src-layout checkout; an installed package keeps its parent directory as before.
library_directory = module_directory.parents[1] if module_directory.parent.name == "src" else module_directory.parent
# Default radas directory
radas_dir = library_directory / "radas_dir"
notebook_dir = library_directory / "notebooks"
