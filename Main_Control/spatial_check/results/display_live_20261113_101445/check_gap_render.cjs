// 使用实际采集帧渲染当前生产组件，检查两条条件同时成立时的说明及反例。
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { createRequire } = require('node:module');

const view = path.resolve(__dirname, '../../../../AI_Visualization/View_Code');
const localRequire = createRequire(path.join(view, 'package.json'));
const { transformSync } = localRequire('esbuild');
const React = localRequire('react');
const { renderToStaticMarkup } = localRequire('react-dom/server');
const source = fs.readFileSync(path.join(view, 'src/classroom.tsx'), 'utf8');
const start = source.indexOf('function GapReadout(');
const end = source.indexOf('\nfunction ClassroomPage()', start);
assert(start >= 0 && end > start, '生产组件未找到，不能使用替代组件');
const code = transformSync(source.slice(start, end) + '\nexports.GapReadout = GapReadout;', {
  loader: 'tsx', jsx: 'automatic', format: 'cjs',
}).code;
const componentModule = { exports: {} };
new Function('require', 'exports', 'module', code)(localRequire, componentModule.exports, componentModule);
const audit = JSON.parse(fs.readFileSync(path.join(__dirname, 'narrowing_audit.json'), 'utf8'));
const cases = [
  { seq: 3508, both: false, note: '当前未到门槛' },
  { seq: 3541, both: true, note: '已满足收窄测量条件' },
  { seq: 3769, both: false, note: '尚在连续确认' },
  { seq: 4791, both: false, note: '当前未到门槛' },
];
const results = cases.map(item => {
  const gap = audit.selectedFrames.find(row => row.seq === item.seq).evidence;
  const html = renderToStaticMarkup(React.createElement(componentModule.exports.GapReadout, { gap }));
  assert(html.includes('检测到新增遮挡'), '不能把实际遮挡主标题替换成收窄');
  assert.equal(html.includes('本帧同时满足收窄与新增遮挡条件'), item.both);
  assert(html.includes(item.note), `帧${item.seq}测量状态错误`);
  assert(html.includes('65%'), '必须显示实际收窄门槛');
  fs.writeFileSync(path.join(__dirname, `gap_render_${item.seq}.html`), html);
  return { seq: item.seq, passed: true, reason: gap.reason, both: item.both, note: item.note };
});
fs.writeFileSync(path.join(__dirname, 'gap_render_checks.json'), JSON.stringify({
  scope: '当前生产GapReadout组件的静态渲染；不构成浏览器画面与现场新验收', cases: results,
}, null, 2));
console.log(JSON.stringify(results, null, 2));
