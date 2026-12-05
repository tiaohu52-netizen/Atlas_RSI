"""Check the Python package's declared paths and single public CLI."""

from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10：tomllib 是 3.11 标准库，tomli 是其回移版本
    import tomli as tomllib
import unittest


RUNTIME = Path(__file__).resolve().parents[2] / "atlas_runtime"


class RuntimePackagingContract(unittest.TestCase):
    def setUp(self):
        with (RUNTIME / "pyproject.toml").open("rb") as stream:
            self.config = tomllib.load(stream)

    def test_readme_path_exists(self):
        readme = self.config["project"]["readme"]
        if isinstance(readme, str):
            self.assertTrue((RUNTIME / readme).is_file(), readme)

    def test_declared_packages_exist_relative_to_package_mapping(self):
        setuptools = self.config["tool"]["setuptools"]
        package_dirs = setuptools.get("package-dir", {})
        for package in setuptools["packages"]:
            with self.subTest(package=package):
                root, *rest = package.split(".")
                if root in package_dirs:
                    directory = RUNTIME / package_dirs[root]
                else:
                    directory = RUNTIME / package_dirs.get("", "") / root
                directory = directory.joinpath(*rest)
                self.assertTrue((directory / "__init__.py").is_file(), str(directory))

    def test_python_distribution_does_not_install_second_atlas_command(self):
        scripts = self.config["project"].get("scripts", {})
        self.assertNotIn("atlas", scripts)


if __name__ == "__main__":
    unittest.main()
