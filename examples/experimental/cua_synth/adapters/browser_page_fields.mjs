// Write browser_page_fields.json: every MobileGym app's state fields, read from the TypeScript type of its store.
//
//   node browser_page_fields.mjs <mobilegym checkout with node_modules> > browser_page_fields.json
//
// A store is a createAppStore* call whose first argument names the app; its state is the first type argument, or the
// initial state's type. A field is "<scalar type>", an object of fields ("*" for an index signature), a one-row list
// of its row's fields, or "any" where the type does not say. Functions (store actions) are left out.
import { createRequire } from "node:module";
import path from "node:path";

const root = path.resolve(process.argv[2] ?? ".");
const ts = createRequire(path.join(root, "package.json"))("typescript");
const STORE_FACTORIES = new Set(["createAppStore", "createVolatileAppStore", "createAppStoreWithActions"]);
const MAX_DEPTH = 10;
const MAX_LITERALS = 8;

const config = ts.getParsedCommandLineOfConfigFile(path.join(root, "tsconfig.json"), {}, {
  ...ts.sys,
  onUnRecoverableConfigFileDiagnostic: (d) => {
    throw new Error(ts.flattenDiagnosticMessageText(d.messageText, "\n"));
  },
});
const program = ts.createProgram(config.fileNames, config.options);
const checker = program.getTypeChecker();

function scalar(type) {
  if (type.flags & ts.TypeFlags.BooleanLike) return "boolean";
  if (type.flags & ts.TypeFlags.StringLiteral) return JSON.stringify(type.value);
  if (type.flags & ts.TypeFlags.NumberLiteral) return String(type.value);
  if (type.flags & ts.TypeFlags.StringLike) return "string";
  if (type.flags & ts.TypeFlags.NumberLike) return "number";
  if (type.flags & ts.TypeFlags.BigIntLike) return "number";
  if (type.flags & ts.TypeFlags.Null) return "null";
  return null;
}

function isCallable(type) {
  return type.getCallSignatures().length > 0 && type.getProperties().length === 0;
}

// a named type from a library (a DOM node, a Google Maps object) is runtime scratch, never JSON state
function isExternal(type) {
  const symbol = type.symbol;
  const decls = symbol?.getDeclarations() ?? [];
  if (!decls.length || symbol.getName().startsWith("__")) return false;
  return decls.every((d) => {
    const rel = path.relative(root, d.getSourceFile().fileName);
    return rel.startsWith("..") || rel.includes("node_modules");
  });
}

function merge(a, b) {
  if (a === undefined) return b;
  if (b === undefined || a === b) return a;
  if (a === "any" || b === "any") return "any";
  if (Array.isArray(a) && Array.isArray(b)) return [merge(a[0], b[0])];
  if (typeof a === "object" && typeof b === "object" && !Array.isArray(a) && !Array.isArray(b)) {
    const out = { ...a };
    for (const [k, v] of Object.entries(b)) out[k] = merge(out[k], v);
    return out;
  }
  if (typeof a === "string" && typeof b === "string") {
    const parts = [...new Set([...a.split("|"), ...b.split("|")])];
    const literals = parts.filter((p) => p.startsWith('"') || /^-?\d/.test(p));
    if (literals.length > MAX_LITERALS) {
      const kinds = new Set(literals.map((p) => (p.startsWith('"') ? "string" : "number")));
      return [...new Set([...parts.filter((p) => !literals.includes(p)), ...kinds])].join("|");
    }
    return parts.join("|");
  }
  // a field that is an object in one member and a scalar in another keeps the object's fields
  return typeof a === "string" ? b : a;
}

function describe(type, depth, stack) {
  if (type.flags & (ts.TypeFlags.Any | ts.TypeFlags.Unknown | ts.TypeFlags.TypeParameter)) return "any";
  if (depth > MAX_DEPTH || stack.has(type)) return "any";
  if (type.isUnion()) {
    let out;
    for (const member of type.types) {
      if (member.flags & (ts.TypeFlags.Undefined | ts.TypeFlags.Void)) continue;
      if (isCallable(member)) continue;
      out = merge(out, describe(member, depth, stack));
    }
    return out ?? "null";
  }
  const leaf = scalar(type);
  if (leaf) return leaf;
  if (checker.isArrayType(type) || checker.isTupleType(type)) {
    const args = checker.getTypeArguments(type);
    let row;
    for (const arg of args) row = merge(row, describe(arg, depth + 1, stack));
    return [row ?? "any"];
  }
  if (!(type.flags & ts.TypeFlags.Object) && !type.isIntersection()) return "any";
  if (isExternal(type)) return "any";
  const next = new Set(stack).add(type);
  const out = {};
  for (const prop of checker.getPropertiesOfType(type)) {
    const propType = checker.getNonNullableType(checker.getTypeOfSymbol(prop));
    if (isCallable(propType)) continue;
    out[prop.getName()] = describe(propType, depth + 1, next);
  }
  const index = checker.getIndexInfosOfType(type);
  for (const info of index) out["*"] = merge(out["*"], describe(info.type, depth + 1, next));
  // a Set, Map or class instance with no data fields says nothing about its JSON
  return Object.keys(out).length || index.length ? out : type.getCallSignatures().length ? undefined : "any";
}

const apps = {};
for (const file of program.getSourceFiles()) {
  const rel = path.relative(root, file.fileName);
  if (rel.startsWith("..") || rel.includes("node_modules") || !/^(apps|system)\//.test(rel)) continue;
  ts.forEachChild(file, function visit(node) {
    if (
      ts.isCallExpression(node) &&
      ts.isIdentifier(node.expression) &&
      STORE_FACTORIES.has(node.expression.text) &&
      node.arguments.length >= 2 &&
      ts.isStringLiteralLike(node.arguments[0])
    ) {
      const type = node.typeArguments?.length
        ? checker.getTypeFromTypeNode(node.typeArguments[0])
        : checker.getTypeAtLocation(node.arguments[1]);
      apps[node.arguments[0].text] = merge(apps[node.arguments[0].text], describe(type, 0, new Set()));
    }
    ts.forEachChild(node, visit);
  });
}
const sorted = Object.fromEntries(Object.keys(apps).sort().map((k) => [k, apps[k]]));
process.stdout.write(JSON.stringify(sorted, null, 1) + "\n");
