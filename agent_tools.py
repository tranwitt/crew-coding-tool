import difflib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from uuid import uuid4

from crewai.tools import tool
import languages
import testkit
from config import Config
from repo_context import (as_newline as _as, list_source_files,
                          text_and_newline as _text_and_newline)
from undo import record_edit


def make_tools(cfg: Config, *, allow_tests: bool = False, on_event=None):
    def emit(action, **details):
        if on_event is not None:
            try:
                on_event({'action': action, **details})
            except Exception:
                pass  # Telemetry must never interfere with file safety.

    @tool('list_project_files')
    def list_project_files() -> str:
        """List the source files in the repository (the languages in config/languages.yaml), including read-only paths."""
        files = list_source_files(cfg, for_edit=False, limit=1000)
        return '\n'.join(files) or '(no editable files found)'

    @tool('read_project_file')
    def read_project_file(filename: str) -> str:
        """Read a source file by its project-relative filename, up to 100000 characters."""
        try:
            path = cfg.file(filename)
            if path.stat().st_size > 300_000:
                return 'ERROR: File too large to read safely'
            content = path.read_text(encoding='utf-8')
            if len(content) > 100_000:
                return 'ERROR: File exceeds 100000 characters'
            return content
        except (ValueError, OSError, UnicodeError) as exc:
            return f'ERROR: {exc}'

    @tool('patch_project_file')
    def patch_project_file(filename: str, old_text: str, new_text: str) -> str:
        """Replace one unique exact fragment in an existing source file; syntax-check, back up, and write atomically. For an empty file, pass an empty old_text and the full content as new_text."""
        try:
            emit('patch_attempt', file=filename)
            path = cfg.file(filename, for_edit=True)
            original_bytes = path.read_bytes()
            if len(original_bytes) > 300_000:
                return 'ERROR: File too large'
            original, newline = _text_and_newline(original_bytes.decode('utf-8'))
            old_text, new_text = _as(old_text, newline), _as(new_text, newline)
            if not original.strip() and not old_text.strip():
                # An empty file has nothing to match: the new text becomes its content.
                revised = new_text
            elif not old_text:
                return 'ERROR: old_text must not be empty'
            else:
                count = original.count(old_text)
                if count != 1:
                    return f'ERROR: Expected exactly one match; found {count}'
                revised = original.replace(old_text, new_text, 1)
            if revised == original:
                emit('patch_no_change', file=filename)
                return 'ERROR: Patch would not change the file'
            check = languages.check_source(path, revised, original=original, root=cfg.root)
            on_disk = (revised.replace('\n', '\r\n') if newline == '\r\n' else revised).encode('utf-8')
            run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + uuid4().hex[:8]
            backup = cfg.backup_root / run_id / path.relative_to(cfg.root)
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, backup)
            # Preserve permissions, and replace atomically on the same filesystem.
            fd, temp_name = tempfile.mkstemp(prefix='.agent-', suffix=path.suffix or '.txt', dir=path.parent)
            try:
                with os.fdopen(fd, 'wb') as output:
                    output.write(on_disk)
                    output.flush()
                    os.fsync(output.fileno())
                shutil.copymode(path, temp_name)
                os.replace(temp_name, path)
            finally:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)
            try:
                record_edit(cfg, filename, backup, original_bytes, on_disk, syntax_check=check or 'passed')
            except Exception:
                # Never leave an untracked edit when journaling fails.
                os.replace(backup, path)
                raise
            emit('patch_success', file=filename, backup=str(backup), **({'check': check} if check else {}))
            diff = ''.join(difflib.unified_diff(original.splitlines(True), revised.splitlines(True), fromfile=filename+' (before)', tofile=filename+' (after)'))
            result = {'status': 'updated', 'file': filename, 'backup': str(backup), 'diff': diff[:16000]}
            if check:
                result['check'] = check  # Written, but the syntax could not be verified here.
            return json.dumps(result)
        except (ValueError, OSError, UnicodeError, SyntaxError, PermissionError) as exc:
            emit('patch_error', file=filename, error=f'{type(exc).__name__}: {exc}')
            return f'ERROR: {type(exc).__name__}: {exc}'

    @tool('create_project_file')
    def create_project_file(filename: str, content: str) -> str:
        """Create a new source file that does not exist yet; syntax-check, write, and journal it for undo."""
        try:
            emit('create_attempt', file=filename)
            path = cfg.file(filename, must_exist=False, for_edit=True)
            if path.exists():
                return 'ERROR: File already exists; use patch_project_file to change it'
            if not content.strip():
                return 'ERROR: content must not be empty'
            if not content.endswith('\n'):
                content += '\n'
            data = content.encode('utf-8')
            if len(data) > 300_000:
                return 'ERROR: File too large'
            missing, parent = [], path.parent
            while not parent.exists():
                missing.append(parent)
                parent = parent.parent
            created_dirs = []
            try:
                for directory in reversed(missing):
                    directory.mkdir()
                    created_dirs.append(directory.relative_to(cfg.root).as_posix())
                # Checked once its folder exists, so includes relative to it resolve.
                check = languages.check_source(path, content, root=cfg.root)
                # Exclusive mode: never overwrite a file that appeared in the meantime.
                with open(path, 'xb') as output:
                    output.write(data)
                    output.flush()
                    os.fsync(output.fileno())
                if testkit.is_native_test(filename):
                    # A C/C++ test must build into a program, not only compile.
                    verdict, output_text = testkit.build_test(cfg.root, filename)
                    if verdict == 'build':
                        raise SyntaxError(f'{path.name} does not build into a test program:\n{output_text}')
                    if verdict == 'none' and not check:
                        check = f'unchecked: {output_text}'
                record_edit(cfg, filename, None, None, data, created_dirs=created_dirs,
                            syntax_check=check or 'passed')
            except Exception:
                # Never leave an untracked file or directory behind.
                if path.is_file() and path.read_bytes() == data:
                    path.unlink()
                for directory in reversed(created_dirs):
                    try:
                        (cfg.root / directory).rmdir()
                    except OSError:
                        pass
                raise
            emit('create_success', file=filename, **({'check': check} if check else {}))
            result = {'status': 'created', 'file': filename, 'lines': content.count('\n')}
            if check:
                result['check'] = check
            return json.dumps(result)
        except (ValueError, OSError, UnicodeError, SyntaxError, PermissionError) as exc:
            emit('create_error', file=filename, error=f'{type(exc).__name__}: {exc}')
            return f'ERROR: {type(exc).__name__}: {exc}'

    @tool('preview_project_patch')
    def preview_project_patch(filename: str, old_text: str, new_text: str) -> str:
        """Preview a targeted exact-text patch without modifying files."""
        try:
            emit('preview_attempt', file=filename)
            path = cfg.file(filename, for_edit=True)
            original, newline = _text_and_newline(path.read_bytes().decode('utf-8'))   # as patch_project_file sees it
            old_text, new_text = _as(old_text, newline), _as(new_text, newline)
            if not original.strip() and not old_text.strip():
                revised = new_text
            else:
                count = original.count(old_text) if old_text else 0
                if count != 1:
                    return f'ERROR: Expected one nonempty match; found {count}'
                revised = original.replace(old_text, new_text, 1)
            check = languages.check_source(path, revised, original=original, root=cfg.root)
            note = f'({check})\n' if check else ''
            return note + ''.join(difflib.unified_diff(original.splitlines(True), revised.splitlines(True), fromfile=filename, tofile=filename+' (proposed)'))[:16000]
        except (ValueError, OSError, UnicodeError, SyntaxError, PermissionError) as exc:
            emit('preview_error', file=filename, error=str(exc))
            return f'ERROR: {exc}'

    @tool('run_pytest')
    def run_pytest(test_path: str = 'tests') -> str:
        """Run pytest against tests/ or a project-relative test_*.py file, with a 120-second timeout."""
        if not allow_tests:
            return 'ERROR: Test execution disabled. Start CLI with --allow-tests in a trusted sandbox.'
        if test_path == 'tests':
            target = cfg.root / 'tests'
        else:
            try:
                target = cfg.file(test_path)
            except (ValueError, OSError) as exc:
                return f'ERROR: {exc}'
            if not target.name.startswith('test_') or 'tests' not in target.relative_to(cfg.root).parts:
                return 'ERROR: Only test_*.py files inside tests/ can be executed'
        if not target.exists():
            return f'ERROR: Test target does not exist: {test_path}'
        try:
            # No bytecode or .pytest_cache in the project: a .pyc written by one run could
            # be reused for a file edited within the same second, testing the old code.
            result = subprocess.run([sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', str(target)],
                                    cwd=cfg.root, capture_output=True, text=True, timeout=120, check=False,
                                    env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'})
            return f'Exit code: {result.returncode}\n{(result.stdout + result.stderr)[-16000:]}'
        except (OSError, subprocess.TimeoutExpired) as exc:
            return f'ERROR: {exc}'

    return [list_project_files, read_project_file, preview_project_patch, patch_project_file,
            create_project_file, run_pytest]
