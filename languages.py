"""The languages the tool may edit, read from config/languages.yaml.

Each language says which file endings belong to it, which code-fence tags a
model may use for it, how an edited file is checked before it is written, and
how the planner's listing outlines it. See the comment at the top of the YAML.
"""
from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path, PurePath

import yaml

CONFIG = Path(__file__).resolve().parent / 'config' / 'languages.yaml'
CHECK_TIMEOUT = 20
OUTLINES = ('python', 'c')


@dataclass(frozen=True)
class Language:
    name: str
    extensions: tuple[str, ...]
    fences: tuple[str, ...]
    checks: tuple[tuple[str, ...], ...] | str  # 'python', or commands to try
    outline: str
    test: tuple[str, ...] | str | None = None  # 'pytest', a build command, or None


def _load(path: Path) -> dict[str, Language]:
    raw = yaml.safe_load(path.read_text(encoding='utf-8')) or {}
    if not isinstance(raw, dict):
        raise ValueError(f'{path.name}: expected a mapping of languages')
    languages, owners = {}, {}
    for name, entry in raw.items():
        if not isinstance(entry, dict):
            raise ValueError(f'{path.name}: {name} must be a mapping')
        extensions = tuple(str(e).lower() for e in entry.get('extensions') or ())
        if not extensions or not all(e.startswith('.') and len(e) > 1 for e in extensions):
            raise ValueError(f'{path.name}: {name}.extensions must list endings such as .c')
        for extension in extensions:
            if extension in owners:
                raise ValueError(f'{path.name}: {extension} is listed for both {owners[extension]} and {name}')
            owners[extension] = name
        check = entry.get('check')
        if check == 'python':
            checks = 'python'
        elif isinstance(check, list) and check and all(isinstance(c, list) and c for c in check):
            checks = tuple(tuple(str(part) for part in command) for command in check)
        else:
            raise ValueError(f'{path.name}: {name}.check must be "python" or a list of commands')
        outline = entry.get('outline', 'c')
        if outline not in OUTLINES:
            raise ValueError(f'{path.name}: {name}.outline must be one of {", ".join(OUTLINES)}')
        fences = tuple(str(f).lower() for f in entry.get('fences') or ())
        test = entry.get('test')
        if isinstance(test, list) and test and all(isinstance(part, str) for part in test):
            if not any('{source}' in part for part in test) or not any('{binary}' in part for part in test):
                raise ValueError(f'{path.name}: {name}.test must contain {{source}} and {{binary}}')
            test = tuple(test)
        elif test not in (None, 'pytest'):
            raise ValueError(f'{path.name}: {name}.test must be "pytest" or a build command')
        languages[str(name)] = Language(str(name), extensions, fences, checks, outline, test)
    if not languages:
        raise ValueError(f'{path.name}: no languages configured')
    return languages


@lru_cache(maxsize=None)
def registry(path: Path = CONFIG) -> dict[str, Language]:
    return _load(path)


def suffixes() -> frozenset[str]:
    return frozenset(e for language in registry().values() for e in language.extensions)


def for_path(path) -> Language | None:
    """The language a file belongs to, by its ending, or None."""
    suffix = PurePath(str(path)).suffix.lower()
    return next((language for language in registry().values() if suffix in language.extensions), None)


def fences_for(path) -> tuple[str, ...]:
    language = for_path(path)
    return language.fences if language else ()


def fence_tag(path) -> str:
    """The tag to ask for in prompts, e.g. ``cpp`` for ``main.cpp``."""
    fences = fences_for(path)
    return fences[0] if fences else ''


def is_python(path) -> bool:
    language = for_path(path)
    return language is not None and language.checks == 'python'


# --------------------------------------------------------------------------
# Checking an edit
# --------------------------------------------------------------------------

_MISSING_INCLUDE = re.compile(r"fatal error: .*(No such file or directory|file not found)", re.I)
# A missing .c/.cpp include is the project's own source at a wrong path, not an SDK header.
_MISSING_SOURCE = re.compile(r"fatal error: '?[^\s:']+\.(?:c|cc|cpp|cxx)'?:? (?:No such file|file not found)", re.I)


def _program(spec: str) -> str | None:
    """First installed program among alternatives written ``cc|gcc|clang``."""
    return next((found for name in spec.split('|') if (found := shutil.which(name))), None)


def _run_check(command, text, path: Path, root: Path | None):
    """Return (passed, output) for one command, or None if it is not installed."""
    program = _program(command[0])
    if program is None:
        return None
    includes = ['-iquote', str(path.parent)]
    if root is not None:
        includes += ['-I', str(root)]
    argv = [program, *includes, *command[1:]]
    try:
        # LC_ALL=C: plain ASCII quotes in the messages the model is shown.
        result = subprocess.run(argv, input=text, capture_output=True, text=True, encoding='utf-8',
                                errors='replace', timeout=CHECK_TIMEOUT, check=False,
                                env={**os.environ, 'LC_ALL': 'C'},
                                cwd=path.parent if path.parent.is_dir() else None)
    except subprocess.TimeoutExpired:
        return False, f'{Path(program).name} timed out after {CHECK_TIMEOUT}s'
    except OSError as exc:
        return None if isinstance(exc, FileNotFoundError) else (False, str(exc))
    return result.returncode == 0, (result.stderr or result.stdout).strip()


def _compile(language: Language, text: str, path: Path, root: Path | None):
    """Return ('pass'|'fail'|'none', first failure output)."""
    failure, ran = '', False
    for command in language.checks:
        outcome = _run_check(command, text, path, root)
        if outcome is None:
            continue
        ran = True
        passed, output = outcome
        if passed:
            return 'pass', ''
        failure = failure or output
    return ('fail', failure) if ran else ('none', '')


def _short(output: str, name: str, lines: int = 8) -> str:
    kept = [line.replace('<stdin>', name) for line in output.splitlines() if line.strip()][:lines]
    return '\n'.join(kept)


def check_source(path, text: str, *, original: str | None = None, root=None) -> str:
    """Check the new text of ``path`` before it is written.

    Returns '' when the check passed, or 'unchecked: <why>' when it could not
    decide. Raises SyntaxError when the edit breaks the file: a Python syntax
    error, or a compiler error in a file that compiled before (or a new file).
    """
    path = Path(path)
    language = for_path(path)
    if language is None:
        raise ValueError(f'No language is configured for {path.suffix or path.name}')
    if language.checks == 'python':
        ast.parse(text, filename=str(path))
        return ''
    root = Path(root) if root is not None else None
    verdict, output = _compile(language, text, path, root)
    if verdict == 'pass':
        return ''
    if verdict == 'none':
        programs = ', '.join(sorted({c[0] for c in language.checks}))
        return f'unchecked: no compiler for {language.name} found ({programs})'
    missing = _MISSING_INCLUDE.search(output)
    if missing and not _MISSING_SOURCE.search(output) and all(
            _MISSING_INCLUDE.search(line) or 'error:' not in line for line in output.splitlines()):
        return 'unchecked: a header it includes is not available here'
    if original is not None and _compile(language, original, path, root)[0] == 'fail':
        return 'unchecked: the file did not compile here before this edit either'
    raise SyntaxError(f'{path.name} does not compile after this edit:\n{_short(output, path.name)}')


# --------------------------------------------------------------------------
# Outlines for the planner's listing
# --------------------------------------------------------------------------

_C_KEYWORDS = frozenset('if for while switch return sizeof do else case typedef static_assert defined'.split())
_C_COMMENTS = re.compile(r'//[^\n]*|/\*.*?\*/', re.S)
_C_STRINGS = re.compile(r'"(?:\\.|[^"\\\n])*"')
_C_TYPE = re.compile(r'^(?:typedef\s+)?(class|struct|enum(?:\s+class)?|union|namespace)\s+([A-Za-z_]\w*)\s*(?:final\s*)?[:{]', re.M)
_C_FUNCTION = re.compile(r'^(?!\s)(?!#)[^;{}()=\n]*?([A-Za-z_][\w:~]*)\s*\(', re.M)
_C_TYPEDEF_NAME = re.compile(r'^\}\s*([A-Za-z_]\w*)\s*;', re.M)        # } Name;  closing a typedef
_C_TYPEDEF_LINE = re.compile(r'^typedef\b[^\n]*\}\s*([A-Za-z_]\w*)\s*;', re.M)  # typedef struct {...} Name;
_C_BLOCK_START = re.compile(r'^(?!\s)[^\n]*\{', re.M)
_C_DEFINE = re.compile(r'^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)(\()?([^\n]*)', re.M)
_C_IFNDEF = re.compile(r'^[ \t]*#[ \t]*ifndef[ \t]+([A-Za-z_]\w*)', re.M)
_C_CONSTANT = re.compile(r'^(?:(?:static|inline|extern)\s+)*(?:constexpr|const)\b[^;=(){}\n]*?\b([A-Za-z_]\w*)'
                         r'\s*(?:\[[^\]\n]*\])?\s*(?:=|\{)', re.M)


def _outline_python(text: str) -> list[str]:
    """Top-level classes and functions, then UPPER_CASE module constants."""
    tree = ast.parse(text)
    names = [('class ' if isinstance(node, ast.ClassDef) else 'def ') + node.name
             for node in tree.body
             if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))]
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        names += [t.id for t in targets if isinstance(t, ast.Name) and t.id.isupper() and len(t.id) > 1]
    return names


def _outline_c(text: str) -> list[str]:
    """Top-level types and functions, then macros and constants, by pattern.

    Good enough for a listing: it tells the planner where a name lives, so a
    request about "the emergency temperature limit" can find EMERGENCY_TEMP_C.
    """
    clean = _C_STRINGS.sub('""', _C_COMMENTS.sub(' ', text))
    found = []
    for match in _C_TYPE.finditer(clean):
        kind = match.group(1).split()[0]
        found.append((match.start(), f'{kind} {match.group(2)}'))
    for match in _C_TYPEDEF_NAME.finditer(clean):
        opener = None
        for opener in _C_BLOCK_START.finditer(clean, 0, match.start()):
            pass
        if opener is not None and opener.group(0).startswith('typedef'):
            found.append((match.start(), f'typedef {match.group(1)}'))
    for match in _C_TYPEDEF_LINE.finditer(clean):
        found.append((match.start(1), f'typedef {match.group(1)}'))
    for match in _C_FUNCTION.finditer(clean):
        name = match.group(1)
        if name.split('::')[-1] in _C_KEYWORDS or name.isupper():
            continue  # control flow, or a macro call such as TEST(...)
        # A definition: the parameter list is followed by a body, not a semicolon.
        rest = clean[match.end():]
        depth, index = 1, 0
        while index < len(rest) and depth:
            depth += {'(': 1, ')': -1}.get(rest[index], 0)
            index += 1
        tail = rest[index:index + 200].lstrip()
        tail = re.sub(r'^(?:const|noexcept|override|final|volatile|&|&&|->\s*[\w:<>*& ]+|\s)*', '', tail)
        if tail.startswith('{') or (tail.startswith(':') and '{' in tail):
            found.append((match.start(), f'{name}()'))
    # Constants come after the code, so a long list of them is what a capped listing drops.
    guards = set(_C_IFNDEF.findall(clean))
    constants = []
    for match in _C_DEFINE.finditer(clean):
        name, function_like, value = match.group(1), match.group(2), match.group(3).strip()
        if not function_like and not value and name in guards:
            continue  # an include guard
        constants.append((match.start(), f'#define {name}' + ('()' if function_like else '')))
    for match in _C_CONSTANT.finditer(clean):
        constants.append((match.start(), f'const {match.group(1)}'))
    return [name for _, name in sorted(found)] + [name for _, name in sorted(constants)]


def outline(path, text: str) -> list[str]:
    """Top-level names of a file, or [] when it cannot be outlined."""
    language = for_path(path)
    if language is None:
        return []
    try:
        return _outline_python(text) if language.outline == 'python' else _outline_c(text)
    except (SyntaxError, ValueError, RecursionError):
        return []
