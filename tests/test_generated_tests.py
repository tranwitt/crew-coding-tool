"""--write-tests and the C/C++ test runner.

C/C++ tests have no framework: a test is a file with assert() calls and its
own main(), built on its own with the project root on the include path.
Tests that need a compiler are skipped when none is installed.
"""
import shutil
import unittest
import unittest.mock
from pathlib import Path

import test_runner
from pipeline import run_edit_pipeline
from test_pipeline import PipelineCase, TASKS
from undo import undo_run

HAS_CC = bool(shutil.which('cc') or shutil.which('gcc') or shutil.which('clang'))
needs_cc = unittest.skipUnless(HAS_CC, 'no C compiler installed')

MOTOR_H = 'typedef struct motor { int rpm; } motor_t;\nint motor_speed(const motor_t *m);\n'
MOTOR_C = ('#include "motor.h"\n\n'
           'int motor_speed(const motor_t *m) {\n'
           '    return m->rpm > 6000 ? 6000 : m->rpm;\n'
           '}\n\n'
           'int main(void) {\n'
           '    motor_t m = {100};\n'
           '    return motor_speed(&m) == 100 ? 0 : 1;\n'
           '}\n')


def motor_edit(limit):
    return ('src/motor.c\n<<<<<<< SEARCH\n    return m->rpm > 6000 ? 6000 : m->rpm;\n=======\n'
            f'    return m->rpm > {limit} ? {limit} : m->rpm;\n>>>>>>> REPLACE\n')


def c_test(*checks):
    body = '\n'.join(f'    {{ motor_t m = {{{rpm}}}; assert(motor_speed(&m) == {want}); }}' for rpm, want in checks)
    return ('```c\n#include <assert.h>\n#define main original_main\n#include "src/motor.c"\n#undef main\n\n'
            f'static void test_limit(void) {{\n{body}\n}}\n\nint main(void) {{\n    test_limit();\n    return 0;\n}}\n```')


class RunnerTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / 'src').mkdir()
        (self.root / 'tests' / 'unit').mkdir(parents=True)
        (self.root / 'src' / 'motor.h').write_text(MOTOR_H)
        (self.root / 'src' / 'motor.c').write_text(MOTOR_C)

    def write(self, name, text):
        (self.root / name).write_text(text)

    def test_only_test_files_of_languages_with_a_build_command_are_found(self):
        for name in ('tests/test_a.c', 'tests/unit/test_b.cpp', 'tests/helper.c', 'tests/test_c.h',
                     'tests/test_d.py', 'src/test_e.c'):
            self.write(name, '')
        self.assertEqual(test_runner.native_tests(self.root), ['tests/test_a.c', 'tests/unit/test_b.cpp'])
        self.assertIsNone(test_runner.run_native_tests(self.root / 'src'))

    @needs_cc
    def test_pass_fail_and_build_error_map_to_pytest_exit_codes(self):
        self.write('tests/test_pass.c', c_test((100, 100), (9000, 6000))[5:-3])
        code, text = test_runner.run_native_tests(self.root)
        self.assertEqual(code, 0, text)
        self.assertIn('PASSED tests/test_pass.c', text)

        self.write('tests/test_fail.c', c_test((9000, 5500))[5:-3])
        code, text = test_runner.run_native_tests(self.root)
        self.assertEqual(code, 1)
        self.assertIn('FAILED tests/test_fail.c', text)
        self.assertIn('motor_speed(&m) == 5500', text)  # the assert message reaches the model
        self.assertNotIn(str(self.root), text)            # paths are project-relative

        self.write('tests/test_build.c', 'int missing(void);\nint main(void) { return missing(); }\n')
        code, text = test_runner.run_native_tests(self.root)
        self.assertEqual(code, 2)
        self.assertIn('BUILD ERROR tests/test_build.c', text)
        self.assertIn('undefined reference', text)  # a link error: compiling alone would not catch it
        self.assertIn('1 passed, 1 failed, 1 did not build', text)
        self.assertEqual(test_runner.build_test(self.root, 'tests/test_build.c')[0], 'build')
        self.assertEqual(test_runner.build_test(self.root, 'tests/test_pass.c'), ('pass', ''))

    def test_without_a_compiler_nothing_is_run(self):
        self.write('tests/test_pass.c', 'int main(void) { return 0; }\n')
        with unittest.mock.patch('languages.shutil.which', return_value=None):
            code, text = test_runner.run_native_tests(self.root)
        self.assertIsNone(code)
        self.assertIn('NOT RUN tests/test_pass.c', text)

    def test_results_are_combined_with_pytest(self):
        native = (1, 'Exit code: 1\nFAILED tests/test_a.c')
        self.assertEqual(test_runner.combine((5, 'Exit code: 5\nno tests ran'), native), native)
        self.assertEqual(test_runner.combine((None, 'ERROR: Test target does not exist: tests'), native), native)
        self.assertEqual(test_runner.combine((0, 'ok'), native)[0], 1)
        self.assertEqual(test_runner.combine((2, 'import error'), (0, 'ok'))[0], 2)
        self.assertEqual(test_runner.combine((0, 'ok'), None), (0, 'ok'))

    def test_generated_test_names(self):
        taken = {'tests/test_motor.c'}
        self.assertEqual(test_runner.test_path_for('src/motor.c', taken.__contains__), 'tests/test_motor_2.c')
        self.assertEqual(test_runner.test_path_for('src/pid.hpp', taken.__contains__), 'tests/test_pid.cpp')
        self.assertEqual(test_runner.test_path_for('app.py', taken.__contains__), 'tests/test_app.py')
        self.assertIsNone(test_runner.test_path_for('src/motor.h', taken.__contains__))

    def test_instructions_name_the_source_and_the_main_rename(self):
        text = test_runner.test_instructions('tests/test_motor.c', ['src/motor.c'])
        self.assertIn('#include "src/motor.c"', text)
        self.assertIn('#define main original_main', text)
        self.assertIn('<assert.h>', text)
        self.assertIn('<cassert>', test_runner.test_instructions('tests/test_pid.cpp', ['src/pid.cpp']))
        self.assertIn('from pkg.util import', test_runner.test_instructions('tests/test_util.py', ['pkg/util.py']))


class GeneratedCTests(PipelineCase):
    ALLOW_TESTS = True

    def setUp(self):
        if not HAS_CC:
            self.skipTest('no C compiler installed')
        super().setUp()
        (self.cfg.root / 'app.py').unlink()        # a C project: no Python files
        shutil.rmtree(self.cfg.root / 'pkg')
        (self.cfg.root / 'src').mkdir()
        (self.cfg.root / 'src' / 'motor.h').write_text(MOTOR_H)
        self.motor = self.cfg.root / 'src' / 'motor.c'
        self.motor.write_text(MOTOR_C)
        self.test_file = self.cfg.root / 'tests' / 'test_motor.c'

    def model(self, edits, test, explained=None):
        edits = iter(edits)

        def answer(task):
            if task.agent.name == 'planner':
                return 'FILE: src/motor.c - the speed limit'
            if task.agent.name == 'explainer':
                if explained is not None:
                    explained.append(task.description)
                return '## Task overview\nok'
            if 'Write the unit test file tests/test_motor.c' in task.description:
                self.assertIn('-    return m->rpm > 6000', task.description)   # the run's diff
                self.assertIn('#define main original_main', task.description)
                return test
            self.assertIn('Edit ONLY src/motor.c', task.description)        # never the generated test
            return next(edits)
        return answer

    def test_a_test_that_fails_before_and_passes_after_is_kept(self):
        explained = []
        status, _ = self.run_flow(self.model([motor_edit(5500)], c_test((9000, 5500), (100, 100)), explained),
                                  {'planner': 'text', 'developer': 'text'}, request='Limit the speed to 5500',
                                  explain=True, write_tests=True)
        self.assertEqual(status['generated_tests'], [{
            'file': 'tests/test_motor.c', 'tests': 'src/motor.c', 'created': True,
            'before': 'failed', 'after': 'passed', 'errors': []}])
        self.assertTrue(status['tests_passed'])
        self.assertIn('Test written by this run, tests/test_motor.c: on the code before this run failed; '
                      'on the changed code passed.', explained[0])
        self.assertTrue(self.test_file.exists())
        undo_run(self.cfg, 'testrun')
        self.assertFalse(self.test_file.exists())
        self.assertEqual(self.motor.read_text(), MOTOR_C)

    def test_a_test_that_passes_on_the_old_code_is_flagged(self):
        explained = []
        status, _ = self.run_flow(self.model([motor_edit(5500)], c_test((100, 100)), explained),
                                  {'planner': 'text', 'developer': 'text'}, explain=True, write_tests=True)
        self.assertEqual(status['generated_tests'][0]['before'], 'passed')
        self.assertIn('It passed before the change, so it does NOT show that the change works.', explained[0])

    def test_a_failing_generated_test_repairs_the_code_not_the_test(self):
        test = c_test((9000, 5500))
        status, calls = self.run_flow(self.model([motor_edit(5000), motor_edit(5500).replace('6000', '5000')], test),
                                      {'planner': 'text', 'developer': 'text'}, write_tests=True)
        self.assertEqual(len(status['repairs']), 1)
        repair_task = calls[-1].description
        self.assertIn('TESTS FAILED', repair_task)
        self.assertIn('FAILED tests/test_motor.c', repair_task)
        self.assertEqual(status['generated_tests'][0]['after'], 'passed')
        self.assertIn('5500', self.motor.read_text())
        self.assertEqual(self.test_file.read_text(), test[5:-3])  # untouched by the repair

    def test_a_test_that_does_not_build_is_retried_with_the_compiler_error(self):
        broken = '```c\n#include "src/motor.c"\nint main(void) { return 0; }\n```'  # two main()s
        answers = iter([broken, c_test((9000, 5500))])
        base = self.model([motor_edit(5500)], None)

        def model(task):
            if 'Write the unit test file' in task.description:
                answer = next(answers)
                if answer != broken:
                    self.assertIn('PREVIOUS ATTEMPT FAILED VALIDATION', task.description)
                    self.assertIn('redefinition of', task.description)
                return answer
            return base(task)

        status, _ = self.run_flow(model, {'planner': 'text', 'developer': 'text'}, write_tests=True)
        self.assertTrue(status['generated_tests'][0]['created'])
        self.assertEqual(status['generated_tests'][0]['before'], 'failed')

    def test_a_test_including_the_source_relative_to_tests_is_checked_not_waved_through(self):
        # Seen in a real run: '#include "../test.c"' while tests/ did not exist yet, and
        # no rename of the source's main(). The check must see the include and the error.
        broken = '```c\n#include <assert.h>\n#include "../src/motor.c"\nint main(void) { return 0; }\n```'
        fixed = c_test((9000, 5500)).replace('#include "src/motor.c"', '#include "../src/motor.c"')
        answers, feedback = iter([broken, fixed]), []
        base = self.model([motor_edit(5500)], None)

        def model(task):
            if 'Write the unit test file' in task.description:
                feedback.append(task.description)
                return next(answers)
            return base(task)

        status, _ = self.run_flow(model, {'planner': 'text', 'developer': 'text'}, write_tests=True)
        self.assertIn('redefinition of', feedback[1])
        self.assertEqual(status['generated_tests'][0]['before'], 'failed')
        self.assertEqual(status['generated_tests'][0]['after'], 'passed')
        self.assertEqual(status['syntax_checks']['tests/test_motor.c'], 'passed')

    def test_a_whitespace_only_change_is_flagged_and_gets_no_test(self):
        reindent = ('src/motor.c\n<<<<<<< SEARCH\n    return m->rpm > 6000 ? 6000 : m->rpm;\n=======\n'
                    '        return m->rpm > 6000 ? 6000 : m->rpm;\n>>>>>>> REPLACE\n')
        explained = []
        status, calls = self.run_flow(self.model([reindent], 'unused', explained),
                                      {'planner': 'text', 'developer': 'text'}, explain=True, write_tests=True)
        self.assertTrue(status['reports'][0]['whitespace_only'])
        self.assertEqual(status['generated_tests'], [])
        self.assertFalse(any('Write the unit test file' in call.description for call in calls))
        self.assertIn('src/motor.c: changed, but only in whitespace', explained[0])

    def test_write_tests_needs_test_execution(self):
        with self.assertRaisesRegex(ValueError, '--allow-tests'):
            run_edit_pipeline(cfg=self.cfg, request='x', runner=self.runner(lambda task: '', {}, []),
                              tasks=TASKS, patch_tool=self.tools['patch_project_file'],
                              create_tool=self.tools['create_project_file'], pytest_tool=self.tools['run_pytest'],
                              allow_tests=False, edits_in_run=self.edits, max_files=6, write_tests=True)


class GeneratedPythonTests(PipelineCase):
    ALLOW_TESTS = True

    def test_a_pytest_test_is_written_and_checked_against_the_old_code(self):
        block = ('app.py\n<<<<<<< SEARCH\n    return "Hello " + name\n=======\n'
                 '    return "Hello, " + name + "!"\n>>>>>>> REPLACE\n')

        def model(task):
            if task.agent.name == 'planner':
                return 'FILE: app.py - change greet()'
            if 'Write the unit test file tests/test_app.py' in task.description:
                self.assertIn('from app import', task.description)
                return ('```python\nfrom app import greet\n\n\ndef test_greet_is_friendly():\n'
                        '    assert greet("Bo") == "Hello, Bo!"\n```')
            return block

        status, _ = self.run_flow(model, {'planner': 'text', 'developer': 'text'}, write_tests=True)
        self.assertEqual(status['generated_tests'][0]['before'], 'failed')
        self.assertEqual(status['generated_tests'][0]['after'], 'passed')
        self.assertTrue(status['tests_passed'])
        self.assertTrue((self.cfg.root / 'tests' / 'test_app.py').exists())


if __name__ == '__main__':
    unittest.main()

