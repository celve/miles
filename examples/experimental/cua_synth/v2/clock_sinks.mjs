// Write mobilegym_clock_sinks.json: every place MobileGym's app and OS code writes a value read from the clock into a
// field, a computed key or an indexed slot, found by following the value with the TypeScript checker.
//
//   node clock_sinks.mjs <mobilegym checkout> [typescript package dir] > inventory/mobilegym_clock_sinks.json
//
// A clock read is a no-argument TimeService clock function, Date.now(), new Date(), performance.now() or
// useClockDate(). Its value is followed through variables, parameters (by call site), functions that return it, and
// the object-literal properties it is written to, to a fixpoint.
import { createRequire } from "node:module";
import path from "node:path";

const root = path.resolve(process.argv[2] ?? ".");
const ts = createRequire(path.join(path.resolve(process.argv[3] ?? root), "package.json"))("typescript");
const ROOTS = ["apps/", "os/", "system/"];
const SKIP = /(\.test\.|\.spec\.|\/tests?\/|\/__tests__\/)/;
const CLOCK_FUNCTIONS = new Set(["now", "realNow", "getDate", "formatTime", "formatDate", "formatDateCN", "getDayOfWeek",
  "getDayOfWeekCN", "getISOString", "getToday", "getBootTime"]);

const config = ts.getParsedCommandLineOfConfigFile(path.join(root, "tsconfig.json"), {}, { ...ts.sys, onUnRecoverableConfigFileDiagnostic() {} });
const program = ts.createProgram(config.fileNames, { ...config.options, noEmit: true });
const checker = program.getTypeChecker();
const rel = (sf) => path.relative(root, sf.fileName).split(path.sep).join("/");
const files = program.getSourceFiles().filter((sf) => {
  const r = rel(sf);
  return ROOTS.some((p) => r.startsWith(p)) && !SKIP.test(r) && r !== "os/TimeService.ts" && /\.tsx?$/.test(r);
});

function sym(node) {
  let s = checker.getSymbolAtLocation(node);
  if (s && s.flags & ts.SymbolFlags.Alias) {
    try { s = checker.getAliasedSymbol(s); } catch { /* unresolved import */ }
  }
  return s;
}
const declaredIn = (s, file) => (s?.declarations ?? []).some((d) => rel(d.getSourceFile()) === file);
const isFunctionLike = (n) => ts.isFunctionLike(n) && !!n.body;

const tainted = new Set(); // variables, parameters and properties holding a clock value
const clockFns = new Set(); // functions whose result holds one
let changed = true;
const taint = (s) => { if (s && !tainted.has(s)) { tainted.add(s); changed = true; } };
const clockFn = (s) => { if (s && !clockFns.has(s)) { clockFns.add(s); changed = true; } };

function isSource(node) {
  if (ts.isNewExpression(node)) return node.expression.getText() === "Date" && !(node.arguments?.length);
  if (!ts.isCallExpression(node)) return false;
  const callee = node.expression;
  const s = sym(ts.isPropertyAccessExpression(callee) ? callee.name : callee);
  if (s && clockFns.has(s)) return true;
  if (node.arguments.length) return false;
  const text = callee.getText();
  if (text === "Date.now" || text === "performance.now") return true;
  const name = s?.name ?? "";
  if (CLOCK_FUNCTIONS.has(name) && declaredIn(s, "os/TimeService.ts")) return true;
  return name === "useClockDate" && declaredIn(s, "os/useSystemTime.ts");
}

function holds(node) {
  let found = false;
  const visit = (n) => {
    if (found || ts.isTypeNode(n) || (n !== node && isFunctionLike(n))) return;
    if (isSource(n)) { found = true; return; }
    if (ts.isIdentifier(n) && !(ts.isPropertyAccessExpression(n.parent) && n.parent.name === n)) {
      const s = ts.isShorthandPropertyAssignment(n.parent) ? checker.getShorthandAssignmentValueSymbol(n.parent) : sym(n);
      if (s && tainted.has(s)) { found = true; return; }
    }
    if (ts.isPropertyAccessExpression(n)) {
      const s = sym(n.name);
      if (s && tainted.has(s)) { found = true; return; }
    }
    ts.forEachChild(n, visit);
  };
  visit(node);
  return found;
}

function returnsClock(fn) {
  if (!fn.body) return false;
  if (!ts.isBlock(fn.body)) return holds(fn.body);
  let found = false;
  const visit = (n) => {
    if (found || (n !== fn && isFunctionLike(n))) return;
    if (ts.isReturnStatement(n) && n.expression && holds(n.expression)) { found = true; return; }
    ts.forEachChild(n, visit);
  };
  visit(fn.body);
  return found;
}

// the literal's own property only: a contextual type's property would carry the value to every row of that type
const propertySymbols = (prop) => [sym(prop.name)];

const sinks = new Map();
function sink(file, node, key) {
  const sf = node.getSourceFile();
  const line = sf.getLineAndCharacterOfPosition(node.getStart(sf)).line + 1;
  const ref = `${file}:${line}`;
  const entry = sinks.get(ref) ?? { sink: ref, keys: [], text: sf.text.split("\n")[line - 1].trim() };
  if (!entry.keys.includes(key)) entry.keys.push(key);
  sinks.set(ref, entry);
}

function pass(sf) {
  const file = rel(sf);
  const visit = (n) => {
    if (ts.isVariableDeclaration(n) && n.initializer) {
      if (isFunctionLike(n.initializer)) {
        if (returnsClock(n.initializer)) clockFn(sym(n.name));
      } else if (ts.isObjectBindingPattern(n.name) && /\buseSystemTime\(/.test(n.initializer.getText())) {
        for (const el of n.name.elements) {
          const name = (el.propertyName ?? el.name).getText();
          if (CLOCK_FUNCTIONS.has(name)) clockFn(sym(el.name));
        }
      } else if (holds(n.initializer)) {
        if (ts.isIdentifier(n.name)) taint(sym(n.name));
        else n.name.elements?.forEach((el) => ts.isBindingElement(el) && taint(sym(el.name)));
      }
    }
    if ((ts.isFunctionDeclaration(n) || ts.isMethodDeclaration(n)) && n.name && returnsClock(n)) {
      clockFn(sym(n.name));
    }
    if (ts.isPropertyAssignment(n)) {
      if (isFunctionLike(n.initializer)) {
        if (returnsClock(n.initializer)) propertySymbols(n).forEach(clockFn);
      } else if (holds(n.initializer)) {
        sink(file, n, ts.isComputedPropertyName(n.name) ? "(key)" : n.name.getText().replace(/^['"]|['"]$/g, ""));
        propertySymbols(n).forEach(taint);
      } else if (ts.isComputedPropertyName(n.name) && holds(n.name.expression)) {
        sink(file, n, "(key)");
      }
    }
    if (ts.isShorthandPropertyAssignment(n) && tainted.has(checker.getShorthandAssignmentValueSymbol(n))) {
      sink(file, n, n.name.text);
      propertySymbols(n).forEach(taint);
    }
    if (ts.isBinaryExpression(n) && n.operatorToken.kind === ts.SyntaxKind.EqualsToken) {
      const left = n.left;
      if (ts.isElementAccessExpression(left) && holds(left.argumentExpression)) sink(file, left, "(key)");
      if (holds(n.right)) {
        if (ts.isIdentifier(left)) taint(sym(left));
        if (ts.isPropertyAccessExpression(left)) { sink(file, left, left.name.text); taint(sym(left.name)); }
        if (ts.isElementAccessExpression(left)) sink(file, left, "(value)");
      }
    }
    if ((ts.isCallExpression(n) || ts.isNewExpression(n)) && n.arguments?.length) {
      const callee = ts.isCallExpression(n) && ts.isPropertyAccessExpression(n.expression) ? n.expression.name : n.expression;
      const decl = sym(callee)?.valueDeclaration;
      const fn = decl && (isFunctionLike(decl) ? decl : decl.initializer && isFunctionLike(decl.initializer) ? decl.initializer : undefined);
      n.arguments.forEach((arg, i) => {
        if (fn && fn.parameters[i] && holds(arg)) taint(sym(fn.parameters[i].name));
        if (/\.(push|unshift)$/.test(n.expression.getText()) && holds(arg) && !ts.isObjectLiteralExpression(arg)) {
          sink(file, arg, "(value)");
        }
      });
    }
    ts.forEachChild(n, visit);
  };
  visit(sf);
}

for (let round = 0; changed && round < 20; round++) {
  changed = false;
  files.forEach(pass);
}
const out = [...sinks.values()].sort((a, b) => {
  const [fa, la] = [a.sink.replace(/:\d+$/, ""), Number(a.sink.split(":").pop())];
  const [fb, lb] = [b.sink.replace(/:\d+$/, ""), Number(b.sink.split(":").pop())];
  return fa < fb ? -1 : fa > fb ? 1 : la - lb;
});
process.stdout.write(JSON.stringify({ schema_version: 1, sinks: out }, null, 1) + "\n");
