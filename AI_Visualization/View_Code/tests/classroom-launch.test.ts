import assert from 'node:assert/strict';
import test from 'node:test';
import { classroomRunnerArgs } from '../server/classroomRunner.ts';

test('实机开始使用佩戴输入和唯一输出，保持原SDK环境', () => {
  const args = classroomRunnerArgs('live', 'backend-run-123');
  assert.ok(args.some(value => value.endsWith('/run_live_contract.py')));
  assert.equal(args[args.indexOf('--ui-run-id') + 1], 'backend-run-123');
  assert.ok(args.includes('--output-ready'));
  assert.ok(args[args.indexOf('--output-ready') + 1].includes('/classroom_output_20261115/'));
  assert.ok(args.includes('--intent-ready'));
  assert.ok(args.includes('--enable-control-mic'));
  assert.ok(args.includes('--launch-output-if-needed'));
  assert.ok(args.some(value => value.includes('/classroom_guidance_524fdd0114da/')));
  assert.ok(args.includes('--guidance-policy'));
  assert.ok(args.includes('--guidance-config'));
  assert.ok(args.some(value => value.startsWith('PYTHONPATH=')));
  assert.ok(!args.includes('--audio-config'));
  assert.ok(!args.includes('--ground-profile'));
});

test('已存录像模式沿用原文件入口', () => {
  const args = classroomRunnerArgs('replay', 'backend-run-123');
  assert.ok(args.some(value => value.endsWith('/classroom_runner.py')));
  assert.equal(args[args.indexOf('--mode') + 1], 'replay');
  assert.ok(!args.includes('--ui-run-id'));
  assert.ok(!args.includes('--enable-control-mic'));
  assert.ok(!args.includes('--launch-output-if-needed'));
});
