"""C and C++ support: which files may be edited, how edits are checked, outlines.

Tests that need a compiler are skipped when none is installed; the
"no compiler" behaviour is tested by hiding the compilers.
"""
import json
import shutil

import pytest

import languages
from agent_tools import make_tools
from config import Config
from edit_protocol import EditError, create_instructions, format_instructions, parse_edits, parse_new_file
from repo_context import describe_repository, files_named_in, list_source_files
from undo import ACTIVE_RUN, get_runs

needs_cc = pytest.mark.skipif(not (shutil.which('cc') or shutil.which('gcc') or shutil.which('clang')),
                              reason='no C compiler installed')
needs_cxx = pytest.mark.skipif(not (shutil.which('c++') or shutil.which('g++') or shutil.which('clang++')),
                               reason='no C++ compiler installed')

MOTOR_H = '''#ifndef MOTOR_H
#define MOTOR_H
typedef struct motor { int rpm; } motor_t;
int motor_speed(const motor_t *m);
#endif
'''
MOTOR_C = '''#include "motor.h"

static int clamp(int v, int lo, int hi)
{
    if (v < lo) return lo;
    return v > hi ? hi : v;
}

int motor_speed(const motor_t *m) {
    return clamp(m->rpm, 0, 6000);
}
'''
CTRL_CPP = '''#include <vector>

namespace ctl {
class Pid final {
public:
    double step(double e) const noexcept { return kp * e; }
    double kp = 1.0;
};
}

template <typename T>
T first(std::vector<T> &v) {
    return v.front();
}
'''


@pytest.fixture
def project(tmp_path):
    root = tmp_path / 'project'
    (root / 'src').mkdir(parents=True)
    (root / 'include').mkdir()
    (root / 'src' / 'motor.h').write_text(MOTOR_H)
    (root / 'src' / 'motor.c').write_text(MOTOR_C)
    (root / 'src' / 'ctrl.cpp').write_text(CTRL_CPP)
    (root / 'src' / 'bsp.c').write_text('#include <vendor/bsp_gpio.h>\nint gpio_init(void) { return bsp_open(0); }\n')
    (root / 'include' / 'units.hpp').write_text('#pragma once\nconstexpr int kMax = 6000;\n')
    (root / 'tool.py').write_text('def run():\n    pass\n')
    (root / 'notes.txt').write_text('not source\n')
    (root / 'main.rs').write_text('fn main() {}\n')
    cfg = Config.create(str(root), str(tmp_path / 'backups'))
    token = ACTIVE_RUN.set('test-run')
    yield root, cfg, {t.name: t for t in make_tools(cfg)}
    ACTIVE_RUN.reset(token)


def journal(cfg):
    return next(run for run in get_runs(cfg) if run['run_id'] == 'test-run')['edits']


def hide_compilers(monkeypatch):
    monkeypatch.setattr(languages.shutil, 'which', lambda name: None)


# -- which files ------------------------------------------------------------

def test_the_table_lists_python_c_and_cpp():
    assert {'.py', '.c', '.h', '.cpp', '.cc', '.cxx', '.hpp', '.hh', '.hxx'} <= languages.suffixes()
    assert languages.for_path('a/b/Motor.CPP').name == 'cpp'
    assert languages.for_path('notes.txt') is None
    assert languages.fence_tag('x.cpp') == 'cpp' and languages.fence_tag('x.py') == 'python'


def test_an_extension_listed_twice_is_rejected(tmp_path):
    table = tmp_path / 'languages.yaml'
    table.write_text('a:\n  extensions: [.x]\n  check: python\n'
                     'b:\n  extensions: [.x]\n  check: python\n')
    with pytest.raises(ValueError, match='both a and b'):
        languages._load(table)


def test_only_configured_languages_are_listed_and_editable(project):
    _, cfg, _ = project
    assert list_source_files(cfg) == ['tool.py', 'include/units.hpp', 'src/bsp.c',
                                      'src/ctrl.cpp', 'src/motor.c', 'src/motor.h']
    for name in ('notes.txt', 'main.rs'):
        with pytest.raises(ValueError, match='not supported'):
            cfg.file(name)


def test_planner_paths_in_any_configured_language_are_found(project):
    _, cfg, _ = project
    plan = 'FILE: src/motor.c - speed\nFILE: include/units.hpp - limit\nFILE: notes.txt - no\nFILE: main.rs - no'
    assert files_named_in(plan, cfg, 6) == ['src/motor.c', 'include/units.hpp']


def test_the_listing_outlines_c_and_cpp(project):
    _, cfg, _ = project
    listing, symbols = describe_repository(cfg, list_source_files(cfg))
    assert symbols['src/motor.c'] == ['clamp()', 'motor_speed()']
    assert symbols['src/motor.h'] == ['struct motor', 'typedef motor_t']  # MOTOR_H is an include guard
    assert symbols['src/ctrl.cpp'] == ['namespace ctl', 'class Pid', 'first()']
    assert 'src/motor.c (11 lines): clamp(), motor_speed()' in listing


def test_the_c_outline_lists_macros_and_constants_after_the_code():
    text = ('#ifndef GREENHOUSE_H\n#define GREENHOUSE_H\n#define HISTORY_SIZE 5\n'
            '#define EMERGENCY_TEMP_C 45.0f\n#define CLAMP(x, lo, hi) ((x) < (lo) ? (lo) : (x))\n'
            'typedef enum {\n    MODE_AUTO,\n} SystemMode;\n'
            'struct sample { int a; } g_sample;\n'
            'static const float kMaxTemp = 50.0f;\n'
            'void process_tick(void) {\n}\n#endif\n')
    assert languages.outline('greenhouse.h', text) == [
        'typedef SystemMode', 'struct sample', 'process_tick()',
        '#define HISTORY_SIZE', '#define EMERGENCY_TEMP_C', '#define CLAMP()', 'const kMaxTemp']


def test_cpp_constants_and_python_module_constants_are_listed():
    assert languages.outline('a.hpp', 'namespace io {\nconstexpr int kPins[] = {1, 2};\n}\n') == ['namespace io', 'const kPins']
    assert languages.outline('a.py', 'MAX_RETRIES = 3\nTIMEOUT: float = 1.5\nx = 1\n\ndef f():\n    pass\n') == [
        'def f', 'MAX_RETRIES', 'TIMEOUT']


def test_the_c_outline_skips_declarations_macros_and_comments():
    text = ('int declared(void);\n/* int commented(void) { } */\nTEST(case_one) {\n}\n'
            'static int\nsplit_line(int a,\n           int b)\n{\n    return a + b;\n}\n'
            'int Pid::reset(int x) const\n{\n    return x;\n}\n')
    assert languages.outline('x.cpp', text) == ['split_line()', 'Pid::reset()']


# -- checks -----------------------------------------------------------------

@needs_cc
def test_a_valid_c_edit_is_written_without_a_note(project):
    root, cfg, tools = project
    result = json.loads(tools['patch_project_file'].run(
        filename='src/motor.c', old_text='0, 6000', new_text='0, 5500'))
    assert result['status'] == 'updated' and 'check' not in result
    assert '5500' in (root / 'src' / 'motor.c').read_text()
    assert journal(cfg)[-1]['syntax_check'] == 'passed'


@needs_cc
def test_an_edit_that_breaks_a_c_file_is_refused(project):
    root, cfg, tools = project
    result = tools['patch_project_file'].run(
        filename='src/motor.c', old_text='return clamp(m->rpm, 0, 6000);', new_text='return clamp(m->rpm, 0, 6000)')
    assert result.startswith('ERROR: SyntaxError: motor.c does not compile'), result
    assert 'motor.c:10:' in result and 'expected' in result
    assert (root / 'src' / 'motor.c').read_text() == MOTOR_C
    assert not any(cfg.backup_root.rglob('motor.c'))


@needs_cc
def test_a_misspelt_member_is_refused_too(project):
    _, _, tools = project
    result = tools['patch_project_file'].run(filename='src/motor.c', old_text='m->rpm', new_text='m->rmp')
    assert result.startswith('ERROR: SyntaxError'), result


@needs_cc
def test_a_header_is_checked(project):
    root, _, tools = project
    result = tools['patch_project_file'].run(
        filename='src/motor.h', old_text='typedef struct motor { int rpm; } motor_t;',
        new_text='typedef struct motor { int rpm; motor_t;')
    assert result.startswith('ERROR: SyntaxError'), result
    ok = json.loads(tools['patch_project_file'].run(
        filename='src/motor.h', old_text='int rpm;', new_text='int rpm;\n    int limit;'))
    assert ok['status'] == 'updated' and 'check' not in ok


@needs_cc
def test_a_missing_vendor_header_makes_the_edit_unchecked_not_refused(project):
    root, _, tools = project
    result = json.loads(tools['patch_project_file'].run(
        filename='src/bsp.c', old_text='bsp_open(0)', new_text='bsp_open(1)'))
    assert result['status'] == 'updated'
    assert result['check'] == 'unchecked: a header it includes is not available here'


@needs_cc
def test_a_missing_source_include_is_an_error_not_a_missing_header(project):
    root, _, tools = project
    result = tools['create_project_file'].run(filename='src/extra.c',
                                              content='#include "../nowhere/motor.c"\nint x(void) { return 1; }\n')
    assert result.startswith('ERROR: SyntaxError'), result


def test_without_a_compiler_the_edit_is_written_and_marked_unchecked(project, monkeypatch):
    hide_compilers(monkeypatch)
    root, _, tools = project
    result = json.loads(tools['patch_project_file'].run(
        filename='src/motor.c', old_text='0, 6000', new_text='0, 5500'))
    assert result['status'] == 'updated'
    assert result['check'].startswith('unchecked: no compiler for c found')
    assert journal(project[1])[-1]['syntax_check'] == result['check']


def test_python_is_still_checked_by_its_parser(project, monkeypatch):
    hide_compilers(monkeypatch)
    _, _, tools = project
    result = tools['patch_project_file'].run(filename='tool.py', old_text='    pass', new_text='    pass(')
    assert result.startswith('ERROR: SyntaxError'), result


@needs_cc
def test_a_c_file_with_windows_line_endings_is_checked_and_keeps_them(project):
    root, _, tools = project
    (root / 'src' / 'motor.c').write_bytes(MOTOR_C.replace('\n', '\r\n').encode())
    result = json.loads(tools['patch_project_file'].run(
        filename='src/motor.c', old_text='0, 6000);\n}', new_text='0, 5500);\n}'))
    assert result['status'] == 'updated' and 'check' not in result
    assert (root / 'src' / 'motor.c').read_bytes() == MOTOR_C.replace('6000', '5500').replace('\n', '\r\n').encode()


@needs_cxx
def test_a_new_cpp_file_must_compile(project):
    root, _, tools = project
    bad = tools['create_project_file'].run(filename='src/pid.cpp', content='int f() { return 1 }\n')
    assert bad.startswith('ERROR: SyntaxError'), bad
    assert not (root / 'src' / 'pid.cpp').exists()
    good = json.loads(tools['create_project_file'].run(
        filename='src/pid.cpp', content='#include "../include/units.hpp"\nint limit() { return kMax; }\n'))
    assert good['status'] == 'created' and 'check' not in good


@needs_cc
def test_preview_reports_the_same_verdict(project):
    _, _, tools = project
    assert tools['preview_project_patch'].run(
        filename='src/motor.c', old_text='m->rpm', new_text='m->rmp').startswith('ERROR:')
    preview = tools['preview_project_patch'].run(filename='src/bsp.c', old_text='bsp_open(0)', new_text='bsp_open(1)')
    assert preview.startswith('(unchecked: a header it includes is not available here)\n')


# -- text answers ------------------------------------------------------------

def test_prompts_ask_for_the_files_own_fence():
    assert '```cpp' in format_instructions('src/ctrl.cpp')
    assert '```c code block' in format_instructions('src/motor.c', empty=True)
    assert '```cpp code' in create_instructions('src/pid.cpp')
    assert '```python' in format_instructions('tool.py')


def test_a_new_c_file_is_taken_from_its_fence():
    assert parse_new_file('Here:\n```c\nint x(void) { return 1; }\n```\n', 'src/x.c') == 'int x(void) { return 1; }\n'
    with pytest.raises(EditError, match='```c code block'):
        parse_new_file('```python\nx = 1\n```', 'src/x.c')


def test_a_whole_cpp_file_in_one_block_is_an_edit():
    source = 'int a() { return 1; }\n'
    edits, no_change = parse_edits('```cpp\nint a() { return 2; }\n```', 'src/a.cpp', source)
    assert not no_change and edits[0].new_text == 'int a() { return 2; }\n'


def test_c_style_placeholders_are_refused():
    source = 'int a() { return 1; }\n'
    with pytest.raises(EditError, match='placeholder'):
        parse_new_file('```c\nint a(void);\n// rest of the code unchanged\n```', 'src/a.c')
    with pytest.raises(EditError, match='placeholder'):
        parse_edits('src/a.c\n<<<<<<< SEARCH\nint a() { return 1; }\n=======\n'
                    'int a() { return 2; }\n/* existing helpers remain here */\n>>>>>>> REPLACE\n', 'src/a.c', source)
