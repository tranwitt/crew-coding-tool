"""Run a project's unit tests without a test framework for compiled languages.

Python tests run with pytest. For a language whose ``test`` entry in
config/languages.yaml is a build command (C, C++), each tests/**/test_*<ext>
file is built into its own program in a temporary directory and run; exit
code 0 is a pass. Results use pytest's exit codes so the pipeline can treat
both alike: 0 passed, 1 a test failed, 2 a test did not build, 5 no tests.

Running tests executes project code: callers only do so with --allow-tests.
"""
from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath

import languages
from config import EXCLUDED

BUILD_TIMEOUT = 120
RUN_TIMEOUT = 30
OUTPUT_LINES = 30


def _tail(text: str, lines: int = OUTPUT_LINES) -> str:
    kept = [line for line in text.splitlines() if line.strip()]
    return '\n'.join((['...'] if len(kept) > lines else []) + kept[-lines:])


def is_native_test(relative) -> bool:
    """A tests/.../test_* file of a language that builds its tests (C, C++)."""
    path = PurePosixPath(str(relative).replace('\\', '/'))
    language = languages.for_path(path)
    return (language is not None and isinstance(language.test, tuple)
            and path.parts[:1] == ('tests',) and path.name.startswith('test_'))


def native_tests(root) -> list[str]:
    """Project-relative C/C++ test files under tests/, sorted."""
    root, found = Path(root), []
    tests = root / 'tests'
    if not tests.is_dir():
        return []
    for directory, dirs, names in os.walk(tests, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDED)
        for name in sorted(names):
            relative = (Path(directory) / name).relative_to(root).as_posix()
            if is_native_test(relative):
                found.append(relative)
    return found


def _build_and_run(root: Path, relative: str, workdir: Path, run: bool = True) -> tuple[str, str]:
    """Return (verdict, output) for one test: 'pass', 'fail', 'build' (error) or 'none' (no compiler).

    With run=False the test is only built: 'pass' then means it built.
    """
    language = languages.for_path(relative)
    program = languages._program(language.test[0])
    if program is None:
        return 'none', f'no compiler for {language.name} found ({language.test[0]})'
    source = root / relative
    binary = workdir / (PurePosixPath(relative).stem + ('.exe' if os.name == 'nt' else ''))
    argv = [program, '-I', str(root), '-iquote', str(source.parent)] + [
        part.replace('{source}', str(source)).replace('{binary}', str(binary)) for part in language.test[1:]]
    env = {**os.environ, 'LC_ALL': 'C'}
    try:
        built = subprocess.run(argv, cwd=root, capture_output=True, text=True, encoding='utf-8',
                               errors='replace', timeout=BUILD_TIMEOUT, check=False, env=env)
    except subprocess.TimeoutExpired:
        return 'build', f'building timed out after {BUILD_TIMEOUT}s'
    except OSError as exc:
        return 'build', str(exc)
    if built.returncode != 0:
        return 'build', _tail(built.stderr or built.stdout).replace(str(root) + os.sep, '')
    if not run:
        return 'pass', ''
    try:
        ran = subprocess.run([str(binary)], cwd=root, capture_output=True, text=True, encoding='utf-8',
                             errors='replace', timeout=RUN_TIMEOUT, check=False, env=env)
    except subprocess.TimeoutExpired:
        return 'fail', f'timed out after {RUN_TIMEOUT}s'
    except OSError as exc:
        return 'fail', str(exc)
    output = _tail(ran.stdout + ran.stderr).replace(str(root) + os.sep, '')
    if ran.returncode != 0:
        return 'fail', f'exit code {ran.returncode}' + (f'\n{output}' if output else '')
    return 'pass', output


def build_test(root, relative) -> tuple[str, str]:
    """Build one C/C++ test without running it: ('pass'|'build'|'none', output)."""
    with tempfile.TemporaryDirectory(prefix='crew-build-') as workdir:
        return _build_and_run(Path(root), relative, Path(workdir), run=False)


def run_native_tests(root, files=None):
    """Build and run C/C++ tests. Returns (exit_code or None, text), or None when there are none.

    The exit code is None only when no test could be built for lack of a compiler.
    """
    root = Path(root)
    files = native_tests(root) if files is None else [f for f in files if is_native_test(f)]
    if not files:
        return None
    verdicts, lines = [], []
    with tempfile.TemporaryDirectory(prefix='crew-tests-') as workdir:
        for relative in files:
            verdict, output = _build_and_run(root, relative, Path(workdir))
            verdicts.append(verdict)
            label = {'pass': 'PASSED', 'fail': 'FAILED', 'build': 'BUILD ERROR', 'none': 'NOT RUN'}[verdict]
            lines.append(f'{label} {relative}' + (f'\n{output}' if output and verdict != 'pass' else ''))
    counts = {v: verdicts.count(v) for v in ('pass', 'fail', 'build', 'none')}
    code = (2 if counts['build'] else 1 if counts['fail'] else
            None if counts['none'] == len(verdicts) else 0)
    summary = (f'{counts["pass"]} passed, {counts["fail"]} failed, {counts["build"]} did not build'
               + (f', {counts["none"]} not run' if counts['none'] else ''))
    return code, f'Exit code: {code}\n' + '\n'.join(lines) + f'\n{summary}'


def run_pytest(root, target='tests'):
    """pytest on a project-relative path. Returns (exit_code or None, text)."""
    try:
        result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', target],
                                cwd=root, capture_output=True, text=True, timeout=120, check=False,
                                env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f'ERROR: {exc}'
    return result.returncode, f'Exit code: {result.returncode}\n' + _tail(result.stdout + result.stderr, 60)


def run_test_file(root, relative):
    """Run one test file by its language. Returns (exit_code or None, text)."""
    language = languages.for_path(relative)
    if language is not None and language.test == 'pytest':
        return run_pytest(root, relative)
    result = run_native_tests(root, [relative])
    return result if result is not None else (None, f'ERROR: {relative} is not a test file this tool can run')


def combine(python, native):
    """Merge (code, text) results from pytest and the native runner into one."""
    if native is None:
        return python
    py_code, py_text = python
    if py_code in (None, 5) and (py_code == 5 or 'does not exist' in py_text):
        return native  # No Python tests (or no tests/ directory at the start of the run).
    n_code = native[0]
    if py_code is None or n_code is None:
        code = None
    else:
        rank = {0: 0, 5: 0, 1: 1}
        code = max(rank.get(py_code, 2), rank.get(n_code, 2))
    return code, f'Exit code: {code}\n[pytest]\n{py_text}\n[C/C++ tests]\n{native[1]}'


# --------------------------------------------------------------------------
# Generated tests
# --------------------------------------------------------------------------

def generated_test_path(source: str, exists) -> str | None:
    """Where a generated test for ``source`` goes: tests/test_<stem>.<ext>, numbered if taken.

    Returns None when the source's language has no tests (a .h header, say).
    """
    language = languages.for_path(source)
    if language is None or language.test is None:
        return None
    stem, extension = PurePosixPath(source).stem, language.extensions[0]
    for number in range(1, 100):
        candidate = f'tests/test_{stem}{"" if number == 1 else f"_{number}"}{extension}'
        if not exists(candidate):
            return candidate
    return None


def generated_test_instructions(test_file: str, sources) -> str:
    """How to write the generated test ``test_file`` for the given project source files."""
    language = languages.for_path(test_file)
    if language.test == 'pytest':
        modules = [PurePosixPath(s).with_suffix('').as_posix().replace('/', '.') for s in sources]
        example = f'from {modules[0]} import ...' if modules else 'from package.module import ...'
        return ('Write pytest tests: plain functions named test_... that check behaviour with assert. '
                f'Import the code under test by its module path from the project root ({example}). '
                'Use only the standard library and pytest; add no dependencies.')
    header = '<assert.h>' if language.name == 'c' else '<cassert>'
    source = sources[0] if sources else 'path/to/file' + language.extensions[0]
    return (f'Write a test program without any test framework. Include {header}. Include the source '
            f'file(s) under test directly by their path from the project root, e.g. #include "{source}" '
            '(the test is built on its own, with the project root on the include path, so include the '
            '.c/.cpp files rather than relying on linking). If an included file defines main(), rename '
            f'it around the include:\n#define main original_main\n#include "{source}"\n#undef main\n'
            'Write one static function per behaviour, checking it with assert(), and a main() that '
            'calls each of them and returns 0. Do not read input, files or the network.')


@contextlib.contextmanager
def original_project(cfg, edits, keep=()):
    """A temporary copy of the project as it was before this run, plus the ``keep`` files.

    Every file the run changed is restored from its first backup, and every
    file it created is removed, except those in ``keep`` (the generated tests).
    """
    with tempfile.TemporaryDirectory(prefix='crew-before-') as tmp:
        copy = Path(tmp) / 'project'
        shutil.copytree(cfg.root, copy, ignore=shutil.ignore_patterns(*EXCLUDED), symlinks=True)
        seen = set()
        for edit in edits:
            name = edit['file']
            if name in seen or name in keep:
                continue
            seen.add(name)
            target = copy / name
            if edit.get('created'):
                target.unlink(missing_ok=True)
            elif edit.get('backup'):
                shutil.copyfile(edit['backup'], target)
        yield copy
